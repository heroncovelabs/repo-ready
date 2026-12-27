"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

All money amounts are ``Decimal`` values quantized to cents. Each amount is
checked for sign on its raw value *before* rounding, so a negative amount such
as ``-0.004`` is refused rather than becoming ``-0.00``.

Lifecycle of a step::

    reserve(step, hold) -> open hold
    settle(step, actual) -> closed; actual < hold releases the remainder,
                            actual > hold is accepted only if the free budget
                            covers the excess (recorded as ``excess``).

Reconciliation invariant (always holds)::

    holds + excess == settled + released + still_on_hold
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised for invalid amounts, invalid transitions, or over-budget requests."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal


@dataclass(frozen=True)
class ReconciliationReport:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


def _to_cents(value: AmountInput, label: str) -> Decimal:
    """Validate sign on the raw value, then quantize to cents (ROUND_HALF_UP)."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{label} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        raw = value
    else:
        try:
            raw = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{label} is not a valid decimal: {value!r}") from exc
    if not raw.is_finite():
        raise LedgerError(f"{label} must be finite")
    if raw < 0:
        raise LedgerError(f"{label} must not be negative: {raw}")
    return raw.quantize(CENT, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: str) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


@dataclass
class WorkflowCostLedger:
    """Tracks a workflow budget cap against per-step holds and settled charges."""

    workflow_cap_usd: AmountInput
    _cap: Decimal = field(init=False, repr=False)
    _holds: dict[str, Decimal] = field(default_factory=dict, init=False, repr=False)
    _seen_steps: set[str] = field(default_factory=set, init=False, repr=False)
    _holds_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _excess_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _settled_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _released_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _reserved_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._cap = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # ------------------------------------------------------------------ helpers
    def _available(self) -> Decimal:
        return self._cap - self._reserved_total - self._settled_total

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    # ---------------------------------------------------------------- mutators
    def reserve(self, step_id: str, hold_usd: AmountInput) -> BalanceSnapshot:
        """Place a hold for ``step_id``. Refused if it exceeds the free budget."""
        _check_step_id(step_id)
        hold = _to_cents(hold_usd, "hold_usd")
        if step_id in self._seen_steps:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        if hold > self._available():
            raise LedgerError(
                f"hold {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._seen_steps.add(step_id)
        self._holds[step_id] = hold
        self._reserved_total += hold
        self._holds_total += hold
        self._record("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: AmountInput) -> BalanceSnapshot:
        """Settle an open hold with the actual charge, releasing any remainder."""
        _check_step_id(step_id)
        actual = _to_cents(actual_usd, "actual_usd")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        excess = actual - hold if actual > hold else Decimal("0.00")
        # _available() already counts this hold, so it is the free budget for any excess.
        if excess > self._available():
            raise LedgerError(
                f"charge {actual} for step {step_id!r} exceeds hold {hold} by {excess}, "
                f"free budget is {self._available()}"
            )
        released = hold - actual if actual < hold else Decimal("0.00")
        del self._holds[step_id]
        self._reserved_total -= hold
        self._settled_total += actual
        self._excess_total += excess
        self._released_total += released
        self._record("settle", step_id, actual)
        if released:
            self._record("release", step_id, released)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open hold without any charge, releasing it in full."""
        _check_step_id(step_id)
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no open reservation")
        hold = self._holds.pop(step_id)
        self._reserved_total -= hold
        self._released_total += hold
        self._record("release", step_id, hold)
        return self.snapshot()

    # ----------------------------------------------------------------- queries
    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved_total,
            settled=self._settled_total,
            available=self._available(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> ReconciliationReport:
        """Return the reconciliation totals; raise ``LedgerError`` if they do not balance."""
        report = ReconciliationReport(
            holds=self._holds_total,
            excess=self._excess_total,
            settled=self._settled_total,
            released=self._released_total,
            still_on_hold=self._reserved_total,
        )
        if not report.balanced:
            raise LedgerError(f"ledger does not reconcile: {report}")
        return report
