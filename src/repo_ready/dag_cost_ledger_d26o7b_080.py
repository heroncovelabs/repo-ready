"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`DagCostLedger` enforces one workflow budget cap.  Each workflow step
first *reserves* a hold, then is *settled* with its actual charge (or its hold
is *released* when the step never runs).

Rules
-----
* All money is :class:`decimal.Decimal`.  Floats are rejected.  Every amount is
  rounded half-up to whole cents on entry, so every stored value is exact.
* ``reserved`` is the sum of open holds.  ``settled`` is the sum of actual
  charges.  ``available = cap - reserved - settled``.
* A reservation is refused when it would push ``reserved + settled`` past the
  cap.
* Settling a step with a charge at or below its hold refunds the remainder
  (``released``).  A charge above its hold is accepted only when the free budget
  covers the excess; the excess is then tracked in ``excess``.  Otherwise it is
  refused.
* Reconciliation invariant, checked by :meth:`DagCostLedger.reconcile`::

      holds_total + excess_total == settled_total + released_total + reserved

  ``holds_total`` is the sum of every hold ever reserved.

Every successful operation appends one entry to an ordered audit log.  Refused
operations raise :class:`LedgerError` and leave no trace.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "LedgerError",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation is refused by the ledger."""


def to_cents(value: object, *, name: str = "amount") -> Decimal:
    """Convert ``value`` to a Decimal rounded half-up to cents.

    Accepts ``Decimal``, ``int`` and ``str``.  Floats, bools and non-finite
    values are rejected.  Values are rounded half-up to two decimal places.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise LedgerError(f"{name} is not a decimal number: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError("step_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time.  All values are cent-rounded Decimals."""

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
    """One successful ledger operation, with the balances after it."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    balances: BalanceSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "balances": self.balances.to_dict(),
        }


@dataclass
class _Hold:
    amount: Decimal
    state: str  # "open" | "settled" | "released"


@dataclass
class DagCostLedger:
    """Budget ledger for one workflow.

    ``workflow_cap_usd`` is the total budget.  Steps are identified by unique
    non-empty string ids.
    """

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False, repr=False)
    _holds: dict[str, _Hold] = field(default_factory=dict, init=False, repr=False)
    _reserved: Decimal = field(default=_ZERO, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _released: Decimal = field(default=_ZERO, init=False, repr=False)
    _holds_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _excess: Decimal = field(default=_ZERO, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        cap = to_cents(self.workflow_cap_usd, name="workflow_cap_usd")
        if cap < 0:
            raise LedgerError("workflow_cap_usd must not be negative")
        self._cap = cap

    # ----------------------------------------------------------------- state
    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Ordered audit entries, oldest first."""
        return tuple(self._log)

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balances=self.snapshot(),
            )
        )

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"{action}: step {step_id!r} has no reservation")
        if hold.state != "open":
            raise LedgerError(f"{action}: step {step_id!r} is already {hold.state}")
        return hold

    # ------------------------------------------------------------ operations
    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``.

        Refused when the id was already reserved (in any state) or when the
        hold would push committed spend past the cap.
        """
        sid = _step_id(step_id)
        amt = to_cents(amount)
        if amt < 0:
            raise LedgerError("reserve: amount must not be negative")
        if sid in self._holds:
            raise LedgerError(f"reserve: step {sid!r} already reserved")
        if amt > self._available():
            raise LedgerError(
                f"reserve: {amt} exceeds available {self._available()} for step {sid!r}"
            )
        self._holds[sid] = _Hold(amount=amt, state="open")
        self._holds_total += amt
        self._reserved += amt
        self._record("reserve", sid, amt)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Settle an open hold with the actual charge.

        A charge below the hold releases the remainder.  A charge above the
        hold is accepted only when the free budget covers the excess.
        """
        sid = _step_id(step_id)
        charge = to_cents(actual, name="actual")
        if charge < 0:
            raise LedgerError("settle: actual charge must not be negative")
        hold = self._open_hold(sid, "settle")
        excess = charge - hold.amount
        if excess > 0 and excess > self._available():
            raise LedgerError(
                f"settle: excess {excess} exceeds free budget {self._available()} "
                f"for step {sid!r}"
            )
        released = hold.amount - charge if excess < 0 else _ZERO
        hold.state = "settled"
        self._reserved -= hold.amount
        self._settled += charge
        if excess > 0:
            self._excess += excess
        else:
            self._released += released
        self._record("settle", sid, charge)
        if released > 0:
            self._record("release_remainder", sid, released)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open hold in full, e.g. when the step never runs."""
        sid = _step_id(step_id)
        hold = self._open_hold(sid, "release")
        hold.state = "released"
        self._reserved -= hold.amount
        self._released += hold.amount
        self._record("release", sid, hold.amount)
        return self.snapshot()

    # --------------------------------------------------------- reconciliation
    def reconcile(self) -> dict[str, str]:
        """Return the reconciliation totals and whether they balance.

        Raises :class:`LedgerError` if ``holds + excess`` does not equal
        ``settled + released + still on hold``.
        """
        left = self._holds_total + self._excess
        right = self._settled + self._released + self._reserved
        if left != right:
            raise LedgerError(f"reconciliation mismatch: {left} != {right}")
        return {
            "holds": str(self._holds_total),
            "excess": str(self._excess),
            "settled": str(self._settled),
            "released": str(self._released),
            "still_on_hold": str(self._reserved),
            "balanced": "true",
        }
