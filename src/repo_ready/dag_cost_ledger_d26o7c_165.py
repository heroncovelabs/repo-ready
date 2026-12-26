"""In-memory USD budget ledger for a multi-step workflow."""

from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_UP

MoneyInput = Decimal | str | int

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

class BudgetExceededError(ValueError):
    """A reservation or settlement would exceed the workflow cap."""

@dataclass(frozen=True, slots=True)
class BalanceSnapshot:
    """Workflow balances in USD; reserved includes only outstanding holds."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One successful transition and the workflow balance immediately after it."""

    sequence: int
    action: str
    step_id: str
    reserved_usd: Decimal
    actual_usd: Decimal | None
    released_usd: Decimal
    balance: BalanceSnapshot

def _usd(value: MoneyInput) -> Decimal:
    """Normalize a nonnegative finite amount using half-up cent rounding."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int)):
        raise TypeError("USD amounts must be Decimal, str, or int, not floats or bools")
    try:
        amount = Decimal(value, context=Context(traps=[InvalidOperation]))
    except InvalidOperation as exc:
        raise ValueError("invalid USD amount") from exc

    if not amount.is_finite() or (amount.is_signed() and not amount.is_zero()):
        raise ValueError("USD amounts must be finite and nonnegative")
    if amount.is_zero():
        return _ZERO

    # Allow enough digits for cents and a possible carry when rounding up.
    # Do not inherit the caller's Decimal precision, rounding mode, or traps.
    context = Context(
        prec=max(3, amount.adjusted() + 4),
        rounding=ROUND_HALF_UP,
        traps=[InvalidOperation],
    )
    return context.quantize(amount, _CENT)

class WorkflowCostLedger:
    """Reserve and settle each step at most once.

    All inputs, including the cap, are rounded to cents before accounting.
    Settlement removes the whole hold, records the actual charge, and makes
    any unused portion available again. An actual charge above the hold may
    draw from available funds but cannot consume another step's hold.
    Rejected operations leave both balances and audit history unchanged.
    """

    def __init__(self, workflow_cap_usd: MoneyInput) -> None:
        cap = _usd(workflow_cap_usd)
        self._balance = BalanceSnapshot(cap, _ZERO, _ZERO, cap)
        self._steps: dict[str, AuditEntry] = {}
        self._audit: list[AuditEntry] = []
        # Every balance is at most the cap, and all use the same cent scale.
        self._arithmetic = Context(prec=len(cap.as_tuple().digits) + 1)

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._balance.cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return an immutable history in transition order."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return self._balance

    def step(self, step_id: str) -> AuditEntry:
        """Return a step's latest entry, or raise KeyError for an unknown step."""
        return self._steps[step_id]

    def reserve(self, step_id: str, amount_usd: MoneyInput) -> AuditEntry:
        """Place a hold for a new step and return its audit entry."""
        self._validate_step_id(step_id)
        if step_id in self._steps:
            raise ValueError(f"step {step_id!r} already has a reservation")

        amount = _usd(amount_usd)
        balance = self._balance
        if amount > balance.available:
            raise BudgetExceededError(f"reservation for step {step_id!r} exceeds available budget")

        arithmetic = self._arithmetic
        updated = BalanceSnapshot(
            cap=balance.cap,
            reserved=arithmetic.add(balance.reserved, amount),
            settled=balance.settled,
            available=arithmetic.subtract(balance.available, amount),
        )
        return self._record("reserve", step_id, amount, None, _ZERO, updated)

    def settle(self, step_id: str, actual_usd: MoneyInput) -> AuditEntry:
        """Replace a step's outstanding hold with its final charge."""
        self._validate_step_id(step_id)
        previous = self._steps.get(step_id)
        if previous is None:
            raise ValueError(f"step {step_id!r} has no reservation")
        if previous.actual_usd is not None:
            raise ValueError(f"step {step_id!r} is already settled")

        actual = _usd(actual_usd)
        hold = previous.reserved_usd
        balance = self._balance
        arithmetic = self._arithmetic
        spendable = arithmetic.add(balance.available, hold)
        if actual > spendable:
            raise BudgetExceededError(f"settlement for step {step_id!r} exceeds available budget")

        released = arithmetic.subtract(hold, actual) if hold > actual else _ZERO
        updated = BalanceSnapshot(
            cap=balance.cap,
            reserved=arithmetic.subtract(balance.reserved, hold),
            settled=arithmetic.add(balance.settled, actual),
            available=arithmetic.subtract(spendable, actual),
        )
        return self._record("settle", step_id, hold, actual, released, updated)

    @staticmethod
    def _validate_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a nonblank string")

    def _record(
        self,
        action: str,
        step_id: str,
        reserved_usd: Decimal,
        actual_usd: Decimal | None,
        released_usd: Decimal,
        balance: BalanceSnapshot,
    ) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            reserved_usd=reserved_usd,
            actual_usd=actual_usd,
            released_usd=released_usd,
            balance=balance,
        )
        self._audit.append(entry)
        self._steps[step_id] = entry
        self._balance = balance
        return entry
