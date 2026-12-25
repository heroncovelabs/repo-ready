"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``) across the steps of a workflow DAG.  Each step first
places a reservation hold; the hold is later either settled with the actual
charge (any unused remainder is released back to the budget) or released in
full.  The ledger never commits more than the cap: ``reserved + settled`` is
always at most ``cap``.

All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
``ROUND_HALF_UP``.  Floats are refused so binary rounding error can never enter
the ledger.  Every successful operation appends an :class:`AuditEntry` carrying
a monotonically increasing sequence number and the resulting
:class:`BalanceSnapshot`; failed operations raise :class:`LedgerError` and leave
the ledger untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

STATE_RESERVED = "reserved"
STATE_SETTLED = "settled"
STATE_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or would break the budget."""


def to_cents(value: Decimal | int | str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"amount is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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
    """One successful ledger operation and the balances it produced."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _StepHold:
    reserved: Decimal
    state: str = STATE_RESERVED


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._steps: dict[str, _StepHold] = {}
        self._audit: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the budget so far."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order the operations were applied."""
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        """Return the step's state, or ``None`` if it was never reserved."""
        hold = self._steps.get(step_id)
        return hold.state if hold else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        amount = to_cents(amount_usd)
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _StepHold(reserved=amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount, ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` against the step's hold and release the rest."""
        hold = self._open_hold(step_id, "settle")
        actual = to_cents(actual_usd)
        if actual > hold.reserved:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold.reserved}"
            )
        remainder = hold.reserved - actual
        hold.state = STATE_SETTLED
        self._reserved -= hold.reserved
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold, returning the whole amount to the budget."""
        hold = self._open_hold(step_id, "release")
        hold.state = STATE_RELEASED
        self._reserved -= hold.reserved
        self._released += hold.reserved
        return self._record("release", step_id, ZERO, hold.reserved)

    def _open_hold(self, step_id: str, action: str) -> _StepHold:
        hold = self._steps.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if hold.state != STATE_RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {hold.state}")
        return hold

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
