"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``) across the steps of a workflow DAG.  Each step first
*reserves* a hold against the cap, then either *settles* it with the actual
charge (releasing any unused remainder back to the budget) or *releases* the
whole hold without charging.

All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
``ROUND_HALF_UP``; floats are rejected so binary rounding error can never
enter the ledger.  Every successful operation appends an :class:`AuditEntry`
with a monotonically increasing sequence number, and :meth:`snapshot` returns
a deterministic :class:`BalanceSnapshot` of the current balances.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")

#: Step lifecycle states.  ``reserved`` is the only state that can transition.
RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid step transitions."""


class OverBudgetError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


def to_cents(amount: Decimal | int | str) -> Decimal:
    """Return ``amount`` as a non-negative Decimal rounded half-up to cents.

    Raises :class:`LedgerError` for floats, booleans, non-numeric or
    non-finite values, and negative amounts.
    """
    if isinstance(amount, (bool, float)) or not isinstance(
        amount, (Decimal, int, str)
    ):
        raise LedgerError(
            f"amount must be Decimal, int or str, got {type(amount).__name__}"
        )
    try:
        value = Decimal(amount)
    except InvalidOperation:
        raise LedgerError(f"amount is not a number: {amount!r}") from None
    if not value.is_finite():
        raise LedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise LedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as fixed-point strings in a stable key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger operation.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle``
    and zero for ``release``; ``released`` is the remainder returned to the
    budget.  ``balance`` is the snapshot taken after the operation.
    """

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str = RESERVED


class WorkflowCostLedger:
    """Budget ledger tracking reservation holds and settled step charges."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order the operations were applied."""
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        """Return the step's lifecycle state, or ``None`` if never reserved."""
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        hold = to_cents(amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` against the step's hold and release the rest.

        The actual charge may not exceed the hold; reserve generously instead.
        """
        actual = to_cents(actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.hold:
            raise OverBudgetError(
                f"actual charge {actual} for step {step_id!r} exceeds hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold without charging, returning it to the budget."""
        step = self._open_step(step_id, "release")
        step.state = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, Decimal("0.00"), step.hold)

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
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
