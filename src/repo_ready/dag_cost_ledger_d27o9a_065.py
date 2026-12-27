"""Track USD reservation holds and actual charges for a multi-step workflow."""

from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from typing import Literal

Amount = Decimal | str | int
_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

class BudgetExceededError(ValueError):
    """The requested commitment would exceed the workflow cap."""

def _usd(value: Amount) -> Decimal:
    """Normalize an exact input to cents, rounding ties away from zero."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int)):
        raise TypeError("USD amounts must be Decimal, str, or int")
    try:
        amount = Decimal(value, context=Context(traps=[InvalidOperation]))
    except InvalidOperation as exc:
        raise ValueError("invalid USD amount") from exc
    if not amount.is_finite() or amount < _ZERO:
        raise ValueError("USD amounts must be finite and non-negative")
    if amount.is_zero():
        return _ZERO

    # Allow one extra digit in case rounding carries into a new whole digit.
    context = Context(
        prec=max(1, amount.adjusted() + 4),
        rounding=ROUND_HALF_UP,
        traps=[InvalidOperation],
    )
    try:
        return amount.quantize(_CENT, context=context)
    except InvalidOperation as exc:
        raise ValueError("USD amount is out of range") from exc

@dataclass(frozen=True)
class BalanceSnapshot:
    """All amounts are USD; reserved includes only outstanding holds."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

@dataclass(frozen=True)
class AuditEntry:
    """One successful transition and its resulting balance."""

    sequence: int
    action: Literal["reserve", "settle"]
    step_id: str
    reserved_usd: Decimal
    settled_usd: Decimal | None
    released_usd: Decimal
    balance: BalanceSnapshot

class WorkflowCostLedger:
    """Reserve once and settle once per step, in any workflow order.

    Amounts are rounded independently on input. A settlement replaces the full
    hold with the actual charge; any charge above the hold must fit within the
    currently available balance. Step IDs cannot be reused after settlement.
    """

    def __init__(self, workflow_cap_usd: Amount) -> None:
        cap = _usd(workflow_cap_usd)
        self._balance = BalanceSnapshot(cap, _ZERO, _ZERO, cap)
        # Successful arithmetic stays between zero and the cap. Give it enough
        # precision for every cent of the cap, independent of the caller.
        self._context = Context(prec=len(cap.as_tuple().digits))
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: set[str] = set()
        self._audit: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._balance.cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return successful transitions in insertion order."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return an immutable view of the current balance."""
        return self._balance

    def reserve(self, step_id: str, amount_usd: Amount) -> AuditEntry:
        """Hold budget for a step that has not been reserved before."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if step_id in self._holds or step_id in self._settled_steps:
            raise ValueError(f"step {step_id!r} already has a reservation")

        hold = _usd(amount_usd)
        balance = self._balance
        if hold > balance.available:
            raise BudgetExceededError("reservation exceeds available workflow budget")

        with localcontext(self._context):
            updated = BalanceSnapshot(
                balance.cap,
                balance.reserved + hold,
                balance.settled,
                balance.available - hold,
            )
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold, None, _ZERO, updated)

    def settle(self, step_id: str, actual_usd: Amount) -> AuditEntry:
        """Replace a step's outstanding hold with its actual charge."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if step_id not in self._holds:
            raise ValueError(f"step {step_id!r} has no outstanding reservation")

        actual = _usd(actual_usd)
        hold = self._holds[step_id]
        balance = self._balance
        with localcontext(self._context):
            spendable = balance.available + hold
            if actual > spendable:
                raise BudgetExceededError("settlement exceeds available workflow budget")
            released = hold - actual if actual < hold else _ZERO
            updated = BalanceSnapshot(
                balance.cap,
                balance.reserved - hold,
                balance.settled + actual,
                spendable - actual,
            )
        del self._holds[step_id]
        self._settled_steps.add(step_id)
        return self._record("settle", step_id, hold, actual, released, updated)

    def _record(
        self,
        action: Literal["reserve", "settle"],
        step_id: str,
        hold: Decimal,
        actual: Decimal | None,
        released: Decimal,
        balance: BalanceSnapshot,
    ) -> AuditEntry:
        entry = AuditEntry(
            len(self._audit) + 1, action, step_id, hold, actual, released, balance
        )
        self._balance = balance
        self._audit.append(entry)
        return entry
