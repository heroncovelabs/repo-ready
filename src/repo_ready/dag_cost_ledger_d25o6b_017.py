"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Each workflow has a budget cap (``workflow_cap_usd``).  Every step first
reserves a hold for its expected cost.  When the step finishes it settles
with its actual cost; any remainder of the hold is released back to the
budget (a partial refund).  A step may also be released without charge.

Invariants::

    available = cap - reserved - settled
    reserved + settled <= cap          (always)

All money is :class:`decimal.Decimal`, quantized to cents with
``ROUND_HALF_UP``.  Floats are rejected so results stay exact.  Every
successful state change appends an :class:`AuditEntry`; snapshots are
plain frozen values, so the same sequence of calls always yields the same
output.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

CENT = Decimal("0.01")

AmountLike = Union[Decimal, int, str]

_PENDING = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(Exception):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError, ValueError):
    """An amount, cap or step identifier is malformed or out of range."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class DuplicateStepError(LedgerError):
    """A step already holds, or has already completed, a reservation."""


class InvalidTransitionError(LedgerError):
    """A step is not in a state that allows the requested operation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a workflow at one point in time (all cents)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event; ``seq`` numbers entries from 1 in order."""

    seq: int
    action: str
    step_id: str
    amount: Decimal


@dataclass(frozen=True)
class StepRecord:
    """Current state of one step."""

    step_id: str
    state: str
    hold: Decimal
    actual: Decimal


def _to_cents(value: object, field: str) -> Decimal:
    """Convert ``value`` to a finite, non-negative Decimal rounded to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{field} is not a decimal number") from exc
    if not amount.is_finite():
        raise InvalidAmountError(f"{field} must be finite")
    if amount < 0:
        raise InvalidAmountError(f"{field} must not be negative")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{field} is too large") from exc


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise InvalidAmountError("step_id must be a non-empty string")
    return step_id


class DagCostLedger:
    """Track reservations and settlements for one workflow against its cap."""

    def __init__(self, workflow_id: str, workflow_cap_usd: AmountLike) -> None:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise InvalidAmountError("workflow_id must be a non-empty string")
        self._workflow_id = workflow_id
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, dict[str, Decimal | str]] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def released_total(self) -> Decimal:
        """Sum of hold remainders returned to the budget so far."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self.available(),
        )

    def step(self, step_id: str) -> StepRecord:
        """Return the current state of ``step_id``."""
        record = self._steps.get(_check_step_id(step_id))
        if record is None:
            raise InvalidTransitionError(f"unknown step {step_id!r}")
        return StepRecord(
            step_id=step_id,
            state=str(record["state"]),
            hold=record["hold"],  # type: ignore[arg-type]
            actual=record["actual"],  # type: ignore[arg-type]
        )

    def _log(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount))

    def reserve(self, step_id: str, amount: AmountLike) -> Decimal:
        """Place a hold of ``amount`` for ``step_id``; returns the held amount."""
        _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if self._reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {step_id!r} exceeds available {self.available()}"
            )
        self._steps[step_id] = {
            "state": _PENDING,
            "hold": hold,
            "actual": Decimal("0.00"),
        }
        self._reserved += hold
        self._log("reserve", step_id, hold)
        return hold

    def _pending(self, step_id: str) -> dict[str, Decimal | str]:
        record = self._steps.get(_check_step_id(step_id))
        if record is None:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation")
        if record["state"] != _PENDING:
            raise InvalidTransitionError(f"step {step_id!r} is already {record['state']}")
        return record

    def settle(self, step_id: str, actual_amount: AmountLike) -> Decimal:
        """Charge ``actual_amount`` against the hold; the remainder is released.

        Returns the released remainder.  The actual cost may not exceed the hold.
        """
        record = self._pending(step_id)
        actual = _to_cents(actual_amount, "actual_amount")
        hold = record["hold"]
        if actual > hold:  # type: ignore[operator]
            raise OverBudgetError(
                f"actual {actual} exceeds reservation {hold} for {step_id!r}"
            )
        remainder = hold - actual  # type: ignore[operator]
        record["state"] = _SETTLED
        record["actual"] = actual
        self._reserved -= hold  # type: ignore[operator]
        self._settled += actual
        self._released += remainder
        self._log("settle", step_id, actual)
        if remainder > 0:
            self._log("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel a pending hold without charge; returns the released amount."""
        record = self._pending(step_id)
        hold = record["hold"]
        record["state"] = _RELEASED
        self._reserved -= hold  # type: ignore[operator]
        self._released += hold  # type: ignore[operator]
        self._log("release", step_id, hold)  # type: ignore[arg-type]
        return hold  # type: ignore[return-value]
