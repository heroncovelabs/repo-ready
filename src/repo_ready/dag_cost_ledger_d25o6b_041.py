"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step reserves a hold before it runs and is
later settled with its actual charge. The ledger guarantees that the sum of
open holds plus settled charges never exceeds the cap.

Rules
-----
* All money is :class:`decimal.Decimal`. ``int`` and ``str`` inputs are
  converted exactly; ``float`` is rejected. Amounts are rounded half-up to
  whole cents on input, so ``0.005`` becomes ``0.01`` and ``0.004`` becomes
  ``0.00``.
* ``reserve(step, hold)`` refuses a hold larger than the available budget
  (``cap - reserved - settled``). A step id may be reserved only once.
* ``settle(step, actual)`` consumes the hold:

  - ``actual <= hold``: the charge is ``actual`` and the remainder
    ``hold - actual`` is released back to the budget (a partial refund).
  - ``actual > hold``: the excess ``actual - hold`` is accepted only if the
    free budget covers it. The excess is tracked separately so that
    reconciliation still balances.

* Settling a step that is not currently reserved (never reserved, or already
  settled) is an invalid transition and changes nothing.

Reconciliation identity, checked by :meth:`WorkflowCostLedger.reconcile`::

    total_holds + total_excess == total_settled + total_released + reserved

Balance snapshots and audit entries carry no timestamps, so the output is
deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class BudgetExceededError(LedgerError):
    """A hold or an excess charge would push commitments past the cap."""


class InvalidTransitionError(LedgerError):
    """An operation is not valid for the step's current state."""


def _money(name: str, value: object) -> Decimal:
    """Convert ``value`` to a finite, non-negative Decimal rounded to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step_id must be a str, got {type(value).__name__}")
    if not value.strip():
        raise LedgerError("step_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at a point in time (all values are cent-quantized)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition. ``seq`` orders entries from 1."""

    seq: int
    action: str  # "reserve" or "settle"
    step_id: str
    amount: Decimal  # the hold for "reserve"; the actual charge for "settle"
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


@dataclass(frozen=True)
class ReconciliationReport:
    total_holds: Decimal
    total_excess: Decimal
    total_settled: Decimal
    total_released: Decimal
    still_on_hold: Decimal
    balanced: bool


@dataclass
class WorkflowCostLedger:
    """Tracks one workflow's budget cap, holds, settlements and refunds."""

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _open: dict[str, Decimal] = field(init=False, default_factory=dict)
    _seen: set[str] = field(init=False, default_factory=set)
    _settled: Decimal = field(init=False, default=_ZERO)
    _holds_total: Decimal = field(init=False, default=_ZERO)
    _released_total: Decimal = field(init=False, default=_ZERO)
    _excess_total: Decimal = field(init=False, default=_ZERO)
    _log: list[AuditEntry] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._cap = _money("workflow_cap_usd", self.workflow_cap_usd)

    # -- state -----------------------------------------------------------

    @property
    def reserved(self) -> Decimal:
        return sum(self._open.values(), _ZERO)

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self._settled,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    # -- transitions -----------------------------------------------------

    def reserve(self, step_id: str, hold: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        step = _step_id(step_id)
        amount = _money("hold", hold)
        if step in self._seen:
            raise InvalidTransitionError(f"step {step!r} already has a reservation")
        if amount > self.available:
            raise BudgetExceededError(
                f"hold {amount} for step {step!r} exceeds available {self.available}"
            )
        self._seen.add(step)
        self._open[step] = amount
        self._holds_total += amount
        self._record("reserve", step, amount)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Settle an open hold with its actual charge, refunding any remainder."""
        step = _step_id(step_id)
        charge = _money("actual", actual)
        if step not in self._open:
            raise InvalidTransitionError(f"step {step!r} is not reserved")
        hold = self._open[step]
        released = _ZERO
        excess = _ZERO
        if charge <= hold:
            released = hold - charge
        else:
            excess = charge - hold
            # Free budget once this hold is consumed is ``available + hold``;
            # the charge fits when its total cost is within that.
            if charge > self.available + hold:
                raise BudgetExceededError(
                    f"charge {charge} for step {step!r} exceeds hold {hold} "
                    f"by {excess}, but only {self.available} is free"
                )
        del self._open[step]
        self._settled += charge
        self._released_total += released
        self._excess_total += excess
        self._record("settle", step, charge, released=released, excess=excess)
        return self.snapshot()

    # -- reconciliation --------------------------------------------------

    def reconcile(self) -> ReconciliationReport:
        """Check ``holds + excess == settled + released + still on hold``."""
        report = ReconciliationReport(
            total_holds=self._holds_total,
            total_excess=self._excess_total,
            total_settled=self._settled,
            total_released=self._released_total,
            still_on_hold=self.reserved,
            balanced=(
                self._holds_total + self._excess_total
                == self._settled + self._released_total + self.reserved
            ),
        )
        return report

    # -- internals -------------------------------------------------------

    def _record(
        self,
        action: str,
        step: str,
        amount: Decimal,
        *,
        released: Decimal = _ZERO,
        excess: Decimal = _ZERO,
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step,
                amount=amount,
                released=released,
                excess=excess,
            )
        )
