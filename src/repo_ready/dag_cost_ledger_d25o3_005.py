"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Before a step runs it places a reservation hold with
:meth:`~WorkflowCostLedger.reserve`; when the step finishes the hold is
reconciled with :meth:`~WorkflowCostLedger.settle`, which charges the actual
cost and releases the unused remainder back to the budget.  A step that never
runs can drop its hold with :meth:`~WorkflowCostLedger.release`.

Every amount is a :class:`~decimal.Decimal` rounded to whole cents with
``ROUND_HALF_UP``; floats are refused so no binary rounding error can enter
the ledger.  Each operation appends an :class:`AuditEntry` carrying the
resulting :class:`BalanceSnapshot`, giving a deterministic, ordered history.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")

RESERVE = "reserve"
SETTLE = "settle"
RELEASE = "release"


class CostLedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests or bad transitions."""


def to_cents(amount: Decimal | int | str) -> Decimal:
    """Return ``amount`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int, str)):
        raise CostLedgerError(
            f"amount must be a Decimal, int or str, not {type(amount).__name__}"
        )
    try:
        value = Decimal(amount)
    except InvalidOperation:
        raise CostLedgerError(f"amount is not a valid number: {amount!r}") from None
    if not value.is_finite():
        raise CostLedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise CostLedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as cent-exact strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ledger operation and the balances immediately after it.

    A settlement is applied atomically, so its ``settle`` and ``release``
    entries carry the same post-reconciliation snapshot.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All audit entries in the order the operations happened."""
        return tuple(self._audit)

    @property
    def released_total(self) -> Decimal:
        """Sum of all hold amounts returned to the budget."""
        return sum(self._released.values(), Decimal("0.00"))

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        reserved = sum(self._holds.values(), Decimal("0.00"))
        settled = sum(self._settled.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``; each step reserves once."""
        _check_step_id(step_id)
        if step_id in self._holds or step_id in self._settled or step_id in self._released:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise CostLedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        return self._record(RESERVE, step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> tuple[AuditEntry, ...]:
        """Charge ``actual`` against the step's hold and release the remainder.

        Returns the ``settle`` entry, followed by a ``release`` entry when part
        of the hold was unused.
        """
        hold = self._open_hold(step_id, SETTLE)
        charge = to_cents(actual)
        if charge > hold:
            raise CostLedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        del self._holds[step_id]
        self._settled[step_id] = charge
        entries = [self._record(SETTLE, step_id, charge)]
        remainder = hold - charge
        if remainder:
            self._released[step_id] = remainder
            entries.append(self._record(RELEASE, step_id, remainder))
        return tuple(entries)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold entirely, returning it to the budget."""
        hold = self._open_hold(step_id, RELEASE)
        del self._holds[step_id]
        self._released[step_id] = hold
        return self._record(RELEASE, step_id, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        _check_step_id(step_id)
        if step_id in self._holds:
            return self._holds[step_id]
        if step_id in self._settled or step_id in self._released:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: its hold is already closed")
        raise CostLedgerError(f"cannot {action} step {step_id!r}: it has no reservation")

    def _record(self, action: str, step_id: str, amount: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
        return entry


def _check_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id.strip():
        raise CostLedgerError("step_id must be a non-empty string")
