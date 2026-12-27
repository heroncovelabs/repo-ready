"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget.  Each step reserves a hold
before it runs, then either settles (charges) or is released.

Rules
-----
* All amounts are :class:`decimal.Decimal`.  ``int``, ``str`` and ``Decimal``
  are accepted; ``float`` and ``bool`` are rejected.  Non-finite values are
  rejected.
* Signs are checked on the value as given, *before* rounding.  Any amount
  below zero (even ``-0.004``) is refused.  Accepted amounts are rounded
  half-up to whole cents.
* ``reserve`` refuses a hold larger than the available budget.
* ``settle`` charges a reserved step.  A charge below its hold releases the
  remainder (partial refund).  A charge above its hold is accepted only when
  the free budget covers the excess (``charge - hold <= available``); the
  excess is counted in the ledger.
* ``release`` cancels an open hold in full.
* Reserving a step id twice is refused, even after the step closed.  Settling
  or releasing a step that is not currently reserved is refused.

Balances
--------
``reserved`` is the sum of open holds, ``settled`` the sum of charges, and
``available = cap - reserved - settled``.  Reconciliation checks::

    holds + excess = settled + released + reserved

where ``holds`` is the sum of every hold ever reserved and ``excess`` the sum
of charges above their hold.

Only the Python standard library is used.  Snapshots and audit entries carry
no timestamps, so identical operation sequences give identical output.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "LedgerError",
    "Reconciliation",
    "ReconciliationError",
    "UnreservedStepError",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap."""


class UnreservedStepError(LedgerError):
    """A step is not in the reserved state required by the operation."""


class ReconciliationError(LedgerError):
    """The ledger books do not balance."""


def _money(name: str, value: object) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    The sign is checked on the raw value, before rounding.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        raw = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not raw.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    if raw < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    try:
        return raw.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{name} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step_id must be a str, got {type(value).__name__}")
    if not value.strip():
        raise LedgerError("step_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time.  All values are Decimal cents."""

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
    """One successful ledger operation.

    ``amount`` is the hold (reserve/release) or the charge (settle).
    ``released`` is the refunded remainder of a hold; ``excess`` is the part of
    a charge above its hold.  Both are zero where they do not apply.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Totals behind the reconciliation identity."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.reserved


@dataclass
class _Step:
    hold: Decimal
    state: str  # "reserved", "settled" or "released"


class CostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._holds = _ZERO
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._excess = _ZERO
        self._log: list[AuditEntry] = []

    # ----- queries -------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self.available(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(_step_id(step_id))
        return None if step is None else step.state

    def reconcile(self) -> Reconciliation:
        """Return the books, or raise :class:`ReconciliationError` if they do not balance."""
        if self.available() < 0:
            raise ReconciliationError("committed amount exceeds the workflow cap")
        result = Reconciliation(
            holds=self._holds,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            reserved=self._reserved,
        )
        if not result.balanced:
            raise ReconciliationError(
                f"holds {self._holds} + excess {self._excess} != settled {self._settled} "
                f"+ released {self._released} + reserved {self._reserved}"
            )
        return result

    # ----- transitions ---------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        sid = _step_id(step_id)
        hold = _money("amount", amount)
        if sid in self._steps:
            raise UnreservedStepError(f"step {sid!r} already has a reservation")
        if hold > self.available():
            raise BudgetExceededError(
                f"hold {hold} for step {sid!r} exceeds available {self.available()}"
            )
        self._steps[sid] = _Step(hold=hold, state="reserved")
        self._holds += hold
        self._reserved += hold
        self._append("reserve", sid, hold, _ZERO, _ZERO)
        return self.snapshot()

    def settle(self, step_id: str, amount: object) -> BalanceSnapshot:
        sid = _step_id(step_id)
        charge = _money("amount", amount)
        step = self._require_reserved(sid, "settle")
        excess_needed = charge - step.hold
        if excess_needed > self.available():
            raise BudgetExceededError(
                f"charge {charge} for step {sid!r} exceeds hold {step.hold} "
                f"by {excess_needed}, more than available {self.available()}"
            )
        refund = step.hold - charge if charge < step.hold else _ZERO
        excess = excess_needed if excess_needed > 0 else _ZERO
        step.state = "settled"
        self._reserved -= step.hold
        self._settled += charge
        self._released += refund
        self._excess += excess
        self._append("settle", sid, charge, refund, excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        sid = _step_id(step_id)
        step = self._require_reserved(sid, "release")
        step.state = "released"
        self._reserved -= step.hold
        self._released += step.hold
        self._append("release", sid, step.hold, step.hold, _ZERO)
        return self.snapshot()

    # ----- internals -----------------------------------------------------

    def _require_reserved(self, sid: str, action: str) -> _Step:
        step = self._steps.get(sid)
        if step is None:
            raise UnreservedStepError(f"cannot {action} step {sid!r}: never reserved")
        if step.state != "reserved":
            raise UnreservedStepError(f"cannot {action} step {sid!r}: already {step.state}")
        return step

    def _append(
        self, action: str, sid: str, amount: Decimal, released: Decimal, excess: Decimal
    ) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=sid,
                amount=amount,
                released=released,
                excess=excess,
            )
        )
