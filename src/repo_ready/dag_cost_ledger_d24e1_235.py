"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a budget cap. Each step first reserves a hold, then settles
with its actual charge; the unused part of the hold is released back to the
available balance (a partial refund). All amounts are :class:`~decimal.Decimal`
values quantized to whole cents with ``ROUND_HALF_UP``. Floats are rejected.

Balances::

    reserved  = sum of active (unsettled) holds
    settled   = sum of settled charges
    available = cap - reserved - settled

Every mutation appends an :class:`AuditEntry`, so the audit log replays to the
same balances.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative decimal value."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class DuplicateReservationError(LedgerError):
    """A step already holds a reservation or has already been settled."""


class UnreservedStepError(LedgerError):
    """A settle or release was attempted for a step without an active hold."""


class LedgerReconciliationError(LedgerError):
    """Recomputed balances disagree with the recorded state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount_usd: Decimal


def _to_cents(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidAmountError(f"{field} must be an int, str or Decimal, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise InvalidAmountError(f"{field} is not a valid decimal: {value!r}") from exc
    else:
        raise InvalidAmountError(f"{field} must be an int, str or Decimal, not {type(value).__name__}")
    if not amount.is_finite():
        raise InvalidAmountError(f"{field} must be finite")
    if amount < 0:
        raise InvalidAmountError(f"{field} must not be negative")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{field} is too large") from exc


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError("step_id must be a non-empty string")
    return step_id


class WorkflowCostLedger:
    """Track reservations and settlements for one workflow against its cap."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        self.workflow_id = _check_step_id(workflow_id)
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    def _settled_total(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse if it would exceed the cap."""
        step_id = _check_step_id(step_id)
        amount = _to_cents(amount_usd, "amount_usd")
        if step_id in self._holds or step_id in self._settled_steps:
            raise DuplicateReservationError(f"step {step_id!r} already has a reservation")
        if self._reserved_total() + self._settled_total() + amount > self._cap:
            raise BudgetExceededError(f"reservation for step {step_id!r} exceeds workflow cap")
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge the actual cost of a reserved step and release the remainder."""
        step_id = _check_step_id(step_id)
        actual = _to_cents(actual_usd, "actual_usd")
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no active reservation")
        hold = self._holds[step_id]
        if actual > hold:
            raise BudgetExceededError(f"settlement for step {step_id!r} exceeds its reservation")
        del self._holds[step_id]
        self._settled_steps[step_id] = actual
        self._record("settle", step_id, actual)
        remainder = hold - actual
        if remainder > 0:
            self._record("release", step_id, remainder)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reservation without any charge."""
        step_id = _check_step_id(step_id)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no active reservation")
        hold = self._holds.pop(step_id)
        self._record("release", step_id, hold)
        return self.snapshot()

    def reconcile(self) -> BalanceSnapshot:
        """Replay the audit log and verify it matches the current balances."""
        holds: dict[str, Decimal] = {}
        settled: dict[str, Decimal] = {}
        for entry in self._log:
            if entry.action == "reserve":
                holds[entry.step_id] = entry.amount_usd
            elif entry.action == "settle":
                holds.pop(entry.step_id, None)
                settled[entry.step_id] = entry.amount_usd
            elif entry.action == "release":
                if entry.step_id in holds and holds[entry.step_id] == entry.amount_usd:
                    del holds[entry.step_id]
        reserved = sum(holds.values(), Decimal("0.00"))
        settled_total = sum(settled.values(), Decimal("0.00"))
        snap = self.snapshot()
        if (
            holds != self._holds
            or settled != self._settled_steps
            or reserved != snap.reserved_usd
            or settled_total != snap.settled_usd
            or snap.available_usd < 0
        ):
            raise LedgerReconciliationError("audit log does not reproduce ledger balances")
        return snap
