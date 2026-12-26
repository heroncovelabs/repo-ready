"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD.  Each step *reserves* an estimated amount
(a hold) before it runs, and then either *settles* with its actual charge or
is *released* without charge.

Model
-----
Let ``committed = reserved + settled`` where ``reserved`` is the sum of open
holds.  The ledger maintains these invariants:

* ``committed <= cap`` at all times; a reservation that would exceed the cap
  is refused.
* A settlement may not exceed its hold.  A charge above its hold is refused
  (it is never accepted with an excess), so no step ever contributes an
  excess amount.
* Reconciliation: ``holds == settled + released + reserved`` where ``holds``
  is the sum of every hold ever placed.

``available = cap - reserved - settled``.

Rules
-----
* Amounts are :class:`decimal.Decimal`, ``int``, or decimal ``str`` literals
  (parsed exactly, never via float).  Floats, booleans, malformed and
  non-finite values are rejected.
* Amounts are rounded half-up to whole cents on entry, so every stored value
  is an exact multiple of ``0.01``.
* Negative amounts are rejected.
* Each step id may be reserved only once for the lifetime of the ledger.
* Only an open hold can be settled or released.

Every successful operation appends an entry to an ordered audit log.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateStepError",
    "InvalidAmountError",
    "LedgerError",
    "OverBudgetError",
    "OverHoldError",
    "UnreservedStepError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

AmountLike = Union[Decimal, int]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is the wrong type, non-finite, or negative."""


class OverBudgetError(LedgerError):
    """A reservation would push committed spend past the workflow cap."""


class DuplicateStepError(LedgerError):
    """A step id was already reserved."""


class UnreservedStepError(LedgerError):
    """The step has no open hold (never reserved, or already closed)."""


class OverHoldError(LedgerError):
    """A settlement charge is larger than the step's hold."""


def to_cents(value: AmountLike, name: str = "amount") -> Decimal:
    """Validate ``value`` and round it half-up to whole cents.

    Raises :class:`InvalidAmountError` for floats, booleans, malformed
    strings, non-finite decimals, or negative values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be Decimal, int or str, not {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value)
        except InvalidOperation as exc:
            raise InvalidAmountError(f"{name} is not a decimal literal") from exc
    elif isinstance(value, int):
        value = Decimal(value)
    if not value.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if value < 0:
        raise InvalidAmountError(f"{name} must not be negative")
    try:
        return value.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:  # pragma: no cover - extreme magnitudes
        raise InvalidAmountError(f"{name} is out of range") from exc


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow ledger, all in USD cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal  # reserve: hold; settle: charge; release: freed hold
    released: Decimal = Decimal("0.00")  # settle only: refunded remainder

    def to_dict(self) -> Dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
        }


@dataclass
class _Hold:
    amount: Decimal


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.

    Use :meth:`reserve`, then :meth:`settle` or :meth:`release` per step.
    """

    workflow_cap_usd: AmountLike
    _cap: Decimal = field(init=False)
    _open: Dict[str, _Hold] = field(init=False, default_factory=dict)
    _seen: set = field(init=False, default_factory=set)
    _holds_total: Decimal = field(init=False, default=Decimal("0.00"))
    _settled: Decimal = field(init=False, default=Decimal("0.00"))
    _released: Decimal = field(init=False, default=Decimal("0.00"))
    _reserved: Decimal = field(init=False, default=Decimal("0.00"))
    _log: List[AuditEntry] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._cap = to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------
    def reserve(self, step_id: str, amount: AmountLike) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``."""
        self._check_step_id(step_id)
        hold = to_cents(amount, "amount")
        if step_id in self._seen:
            raise DuplicateStepError(f"step {step_id!r} already reserved")
        committed = self._reserved + self._settled
        if committed + hold > self._cap:
            raise OverBudgetError(
                f"hold {hold} for {step_id!r} exceeds available "
                f"{self._cap - committed}"
            )
        self._seen.add(step_id)
        self._open[step_id] = _Hold(hold)
        self._reserved += hold
        self._holds_total += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: AmountLike) -> AuditEntry:
        """Charge ``actual`` against the open hold and refund the remainder."""
        hold = self._require_open(step_id)
        charge = to_cents(actual, "actual")
        if charge > hold.amount:
            raise OverHoldError(
                f"charge {charge} for {step_id!r} exceeds hold {hold.amount}"
            )
        remainder = hold.amount - charge
        del self._open[step_id]
        self._reserved -= hold.amount
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, released=remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the open hold for ``step_id`` without any charge."""
        hold = self._require_open(step_id)
        del self._open[step_id]
        self._reserved -= hold.amount
        self._released += hold.amount
        return self._record("release", step_id, hold.amount)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def open_holds(self) -> Dict[str, Decimal]:
        """Open holds keyed by step id, in reservation order."""
        return {sid: h.amount for sid, h in self._open.items()}

    def audit_log(self) -> List[AuditEntry]:
        return list(self._log)

    def reconcile(self) -> Dict[str, str]:
        """Check ``holds == settled + released + reserved``.

        Returns the four totals as strings.  Raises :class:`LedgerError` if the
        identity does not hold, which would indicate a bug.
        """
        if self._holds_total != self._settled + self._released + self._reserved:
            raise LedgerError(
                "reconciliation mismatch: "
                f"holds={self._holds_total} settled={self._settled} "
                f"released={self._released} reserved={self._reserved}"
            )
        return {
            "holds": str(self._holds_total),
            "settled": str(self._settled),
            "released": str(self._released),
            "reserved": str(self._reserved),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _require_open(self, step_id: str) -> _Hold:
        self._check_step_id(step_id)
        hold: Optional[_Hold] = self._open.get(step_id)
        if hold is None:
            raise UnreservedStepError(f"step {step_id!r} has no open hold")
        return hold

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        released: Decimal = Decimal("0.00"),
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
        )
        self._log.append(entry)
        return entry
