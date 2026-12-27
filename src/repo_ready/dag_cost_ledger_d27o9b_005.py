"""Exact USD budgeting for the steps of a workflow."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation
from typing import Literal

Money = Decimal | str | int
_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

def _usd(value: Money, field: str) -> Decimal:
    """Validate a nonnegative amount before rounding it to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int)):
        raise TypeError(f"{field} must be a Decimal, a decimal string, or an integer")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{field} must be a valid decimal amount") from exc
    if not amount.is_finite() or amount < _ZERO:
        raise ValueError(f"{field} must be finite and nonnegative")
    if amount.is_zero():
        return _ZERO

    # Allow two fractional digits and an extra digit for a rounding carry.
    # An explicit context keeps rounding independent of the caller's context.
    context = Context(prec=max(3, amount.adjusted() + 4), rounding=ROUND_HALF_UP)
    try:
        return context.quantize(amount, _CENT)
    except InvalidOperation as exc:
        raise ValueError(f"{field} cannot be represented in cents") from exc

def _validate_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError("step_id must be a nonempty string")

class BudgetExceededError(ValueError):
    """A reservation or settlement would exceed the workflow cap."""

@dataclass(frozen=True, slots=True)
class BalanceSnapshot:
    """Workflow totals in USD; reserved includes only outstanding holds."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

@dataclass(frozen=True, slots=True)
class AuditEntry:
    """A successful transition and its resulting balance."""

    sequence: int
    action: Literal["reserve", "settle"]
    step_id: str
    reserved_usd: Decimal
    actual_usd: Decimal | None
    released_usd: Decimal
    balance: BalanceSnapshot

class WorkflowCostLedger:
    """Reserve and reconcile USD costs for uniquely identified workflow steps.

    The cap, holds, and charges are each rounded to cents, with ties rounded
    up. A step can be reserved and settled once, including for zero dollars.
    Settlement consumes the hold, returns its unused portion to the available
    balance, and may use available funds to cover a charge above the hold.
    Rejected operations leave the balance, step state, and audit log unchanged.
    """

    def __init__(self, workflow_cap_usd: Money) -> None:
        cap = _usd(workflow_cap_usd, "workflow_cap_usd")
        # All balance arithmetic stays within the cap, so its coefficient
        # determines the precision needed to represent every total exactly.
        self._money = Context(prec=len(cap.as_tuple().digits))
        self._balance = BalanceSnapshot(cap, _ZERO, _ZERO, cap)
        self._steps: dict[str, AuditEntry] = {}
        self._audit: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._balance.cap

    def snapshot(self) -> BalanceSnapshot:
        """Return an immutable snapshot of the current workflow balance."""
        return self._balance

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return successful operations in chronological order."""
        return tuple(self._audit)

    def reserve(self, step_id: str, amount_usd: Money) -> AuditEntry:
        """Place a hold on available funds for a new step."""
        _validate_step_id(step_id)
        if step_id in self._steps:
            raise ValueError(f"step {step_id!r} already has a reservation")
        hold = _usd(amount_usd, "amount_usd")
        balance = self._balance
        if hold > balance.available:
            raise BudgetExceededError(f"reservation for step {step_id!r} exceeds available budget")

        return self._record(
            action="reserve",
            step_id=step_id,
            hold=hold,
            actual=None,
            released=_ZERO,
            reserved=self._money.add(balance.reserved, hold),
            settled=balance.settled,
        )

    def settle(self, step_id: str, actual_usd: Money) -> AuditEntry:
        """Replace an outstanding hold with the actual charge."""
        _validate_step_id(step_id)
        previous = self._steps.get(step_id)
        if previous is None:
            raise ValueError(f"step {step_id!r} has no reservation")
        if previous.action == "settle":
            raise ValueError(f"step {step_id!r} has already been settled")
        actual = _usd(actual_usd, "actual_usd")
        hold = previous.reserved_usd
        balance = self._balance
        if actual > self._money.add(balance.available, hold):
            raise BudgetExceededError(f"settlement for step {step_id!r} exceeds available budget")

        return self._record(
            action="settle",
            step_id=step_id,
            hold=hold,
            actual=actual,
            released=max(_ZERO, self._money.subtract(hold, actual)),
            reserved=self._money.subtract(balance.reserved, hold),
            settled=self._money.add(balance.settled, actual),
        )

    def _record(
        self,
        *,
        action: Literal["reserve", "settle"],
        step_id: str,
        hold: Decimal,
        actual: Decimal | None,
        released: Decimal,
        reserved: Decimal,
        settled: Decimal,
    ) -> AuditEntry:
        cap = self._balance.cap
        available = self._money.subtract(self._money.subtract(cap, reserved), settled)
        balance = BalanceSnapshot(cap, reserved, settled, available)
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            reserved_usd=hold,
            actual_usd=actual,
            released_usd=released,
            balance=balance,
        )
        self._steps[step_id] = entry
        self._audit.append(entry)
        self._balance = balance
        return entry
