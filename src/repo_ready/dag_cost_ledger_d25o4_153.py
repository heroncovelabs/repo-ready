"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow-wide budget cap in US dollars.
Each step first *reserves* a hold, then is *settled* with its actual cost, or
*released* (cancelled) without cost.

Rules, applied uniformly:

* All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
  ``ROUND_HALF_UP``.  ``float`` inputs are rejected so no binary rounding can
  creep in; ``int``, ``str`` and ``Decimal`` inputs are accepted.  Negative
  amounts are rejected.
* ``reserved`` is the sum of open holds, ``settled`` the sum of settled actual
  charges, and ``available = cap - reserved - settled``.  A reservation is
  refused unless it fits within ``available``.
* Settling with an actual cost **at or below** the hold settles the actual
  cost and releases the remainder (a partial refund).
* Settling with an actual cost **above** the hold is accepted only when the
  excess fits in the free budget (``available`` before settlement, which still
  counts the hold).  The excess is recorded separately, so the reconciliation
  identity holds::

      holds + excess == settled + released + on_hold

  Otherwise the charge is refused and the step stays open.

Refused operations raise :class:`DagCostLedgerError` and change nothing, so
they are not written to the audit log.  Every successful operation appends one
:class:`AuditEntry` with a sequence number; the log, snapshots and
reconciliation contain no timestamps and are fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CENT",
    "DagCostLedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

_OPEN = "open"
_SETTLED = "settled"
_RELEASED = "released"


class DagCostLedgerError(ValueError):
    """Raised for invalid amounts, refused over-commitments and invalid transitions."""


def to_cents(value: Any, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative :class:`Decimal` rounded to whole cents.

    Rounding is ``ROUND_HALF_UP``; for example ``0.005`` becomes ``0.01`` and
    ``0.004`` becomes ``0.00``.  Negative inputs are rejected before rounding,
    so ``-0.001`` is an error rather than a silent zero.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation as exc:
            raise DagCostLedgerError(f"{field} is not a decimal number: {value!r}") from exc
    else:
        raise TypeError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if not number.is_finite():
        raise DagCostLedgerError(f"{field} must be finite")
    if number < 0:
        raise DagCostLedgerError(f"{field} must not be negative")
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise DagCostLedgerError(f"{field} is too large") from exc


def _validate_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagCostLedgerError(f"{field} must be a non-empty string")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, all rounded to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, in the order it happened."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal  # reserved amount, actual cost, or released hold
    released: Decimal  # remainder returned to the budget (settle/release)
    excess: Decimal  # charge above the hold, drawn from free budget (settle)
    available_after: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Totals for the identity ``holds + excess == settled + released + on_hold``."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.on_hold


@dataclass
class _Hold:
    reserved: Decimal
    state: str = _OPEN
    actual: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger for one workflow, tracking holds per step."""

    def __init__(self, workflow_id: str, workflow_cap_usd: Any) -> None:
        self.workflow_id = _validate_name(workflow_id, "workflow_id").strip()
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._log: list[AuditEntry] = []

    # -- balances -----------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    def _reserved(self) -> Decimal:
        return sum(
            (h.reserved for h in self._holds.values() if h.state == _OPEN),
            Decimal("0.00"),
        )

    def _settled(self) -> Decimal:
        return sum(
            (h.actual for h in self._holds.values() if h.state == _SETTLED),
            Decimal("0.00"),
        )

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved(),
            settled=self._settled(),
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        """Return ``"open"``, ``"settled"``, ``"released"`` or ``None`` if never reserved."""
        hold = self._holds.get(step_id)
        return None if hold is None else hold.state

    # -- transitions --------------------------------------------------------

    def _record(self, action: str, step_id: str, amount: Decimal,
                released: Decimal, excess: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                excess=excess,
                available_after=self._available(),
            )
        )

    def reserve(self, step_id: Any, amount: Any) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``; refused if it exceeds ``available``."""
        step_id = _validate_name(step_id, "step_id")
        hold_amount = to_cents(amount, "amount")
        if step_id in self._holds:
            raise DagCostLedgerError(f"step {step_id!r} already has a reservation")
        if hold_amount > self._available():
            raise DagCostLedgerError(
                f"reservation for {step_id!r} ({hold_amount}) exceeds available budget"
            )
        self._holds[step_id] = _Hold(reserved=hold_amount)
        self._record("reserve", step_id, hold_amount, Decimal("0.00"), Decimal("0.00"))
        return self.snapshot()

    def settle(self, step_id: Any, actual: Any) -> BalanceSnapshot:
        """Settle an open hold with its actual cost, refunding any remainder."""
        step_id = _validate_name(step_id, "step_id")
        actual_cost = to_cents(actual, "actual")
        hold = self._open_hold(step_id, "settle")
        zero = Decimal("0.00")
        if actual_cost <= hold.reserved:
            released = hold.reserved - actual_cost
            excess = zero
        else:
            excess = actual_cost - hold.reserved
            if excess > self._available():
                raise DagCostLedgerError(
                    f"charge for {step_id!r} exceeds its hold by {excess}, "
                    "which is more than the free budget"
                )
            released = zero
        hold.state = _SETTLED
        hold.actual = actual_cost
        hold.released = released
        hold.excess = excess
        self._record("settle", step_id, actual_cost, released, excess)
        return self.snapshot()

    def release(self, step_id: Any) -> BalanceSnapshot:
        """Cancel an open hold without charge, returning its full amount to the budget."""
        step_id = _validate_name(step_id, "step_id")
        hold = self._open_hold(step_id, "release")
        hold.state = _RELEASED
        hold.released = hold.reserved
        self._record("release", step_id, hold.reserved, hold.reserved, Decimal("0.00"))
        return self.snapshot()

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise DagCostLedgerError(f"cannot {action} unreserved step {step_id!r}")
        if hold.state != _OPEN:
            raise DagCostLedgerError(
                f"cannot {action} step {step_id!r}: it is already {hold.state}"
            )
        return hold

    # -- reconciliation -----------------------------------------------------

    def reconcile(self) -> Reconciliation:
        """Compare totals with ``holds + excess == settled + released + on_hold``.

        Raises :class:`DagCostLedgerError` if the identity does not hold.
        """
        zero = Decimal("0.00")
        holds = sum((h.reserved for h in self._holds.values()), zero)
        excess = sum((h.excess for h in self._holds.values()), zero)
        settled = sum((h.actual for h in self._holds.values() if h.state == _SETTLED), zero)
        released = sum((h.released for h in self._holds.values()), zero)
        on_hold = self._reserved()
        result = Reconciliation(
            holds=holds,
            excess=excess,
            settled=settled,
            released=released,
            on_hold=on_hold,
        )
        if not result.balanced:
            raise DagCostLedgerError("ledger does not reconcile")
        return result
