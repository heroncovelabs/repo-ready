"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap (``workflow_cap_usd``).  Each step first reserves
a hold, then is settled with its actual charge (or its hold is released).

Rules
-----
* Amounts are :class:`decimal.Decimal`, quantized to cents (ROUND_HALF_UP).
  Floats are rejected.  Negative amounts are rejected.
* ``reserve`` refuses a hold that would push ``settled + reserved`` past the cap.
* ``settle`` with a charge ``C`` against a hold ``R``:
  - ``C <= R``: ``settled += C``, ``released += R - C``.
  - ``C > R``: the excess ``C - R`` is accepted only if it fits in the free
    budget (``cap - settled - reserved``, counting this hold as released).
    It is booked as ``excess``; ``settled`` grows by the full ``C``.
* ``release`` cancels an open hold and books the whole hold as ``released``.

Reconciliation identity (always holds when every step goes through the API)::

    reserved_total + excess = settled + released + reserved

where ``reserved_total`` is the sum of every hold ever placed and ``reserved``
is the sum of holds still open.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "Reconciliation",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when a ledger operation is refused."""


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
    balance_after: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation:
    reserved_total: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    lhs: Decimal
    rhs: Decimal
    balanced: bool


def _money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _require_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError("step_id must be a non-empty string")
    return step_id


@dataclass
class _Hold:
    amount: Decimal
    closed: bool = False


@dataclass
class CostLedger:
    """Budget ledger for one workflow.  All amounts are cent-quantized Decimals."""

    workflow_cap_usd: Decimal
    _holds: dict[str, _Hold] = field(default_factory=dict, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _released: Decimal = field(default=_ZERO, init=False, repr=False)
    _excess: Decimal = field(default=_ZERO, init=False, repr=False)
    _reserved_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _reserved_open: Decimal = field(default=_ZERO, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        cap = _money("workflow_cap_usd", self.workflow_cap_usd)
        if cap < 0:
            raise LedgerError("workflow_cap_usd must not be negative")
        self.workflow_cap_usd = cap

    # ----- queries -------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        cap = self.workflow_cap_usd
        return BalanceSnapshot(
            cap=cap,
            reserved=self._reserved_open,
            settled=self._settled,
            available=cap - self._reserved_open - self._settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        lhs = self._reserved_total + self._excess
        rhs = self._settled + self._released + self._reserved_open
        return Reconciliation(
            reserved_total=self._reserved_total,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            reserved=self._reserved_open,
            lhs=lhs,
            rhs=rhs,
            balanced=lhs == rhs,
        )

    # ----- transitions ---------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        step_id = _require_step_id(step_id)
        hold = _money("amount", amount)
        if hold < 0:
            raise LedgerError("reservation amount must not be negative")
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        snap = self.snapshot()
        if hold > snap.available:
            raise LedgerError(
                f"reservation {hold} for step {step_id!r} exceeds available budget {snap.available}"
            )
        self._holds[step_id] = _Hold(amount=hold)
        self._reserved_total += hold
        self._reserved_open += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, charge: object) -> BalanceSnapshot:
        step_id = _require_step_id(step_id)
        actual = _money("charge", charge)
        if actual < 0:
            raise LedgerError("charge must not be negative")
        hold = self._open_hold(step_id, "settle")
        if actual > hold.amount:
            excess = actual - hold.amount
            # After settling, settled + open holds = old + actual + (open - hold);
            # that must stay within the cap, i.e. excess <= current available.
            free_budget = self.snapshot().available
            if excess > free_budget:
                raise LedgerError(
                    f"charge {actual} for step {step_id!r} exceeds hold {hold.amount} "
                    f"and excess {excess} exceeds free budget {free_budget}"
                )
            self._excess += excess
            refund = _ZERO
        else:
            refund = hold.amount - actual
        self._released += refund
        self._settled += actual
        self._reserved_open -= hold.amount
        hold.closed = True
        return self._record("settle", step_id, actual)

    def release(self, step_id: str) -> BalanceSnapshot:
        step_id = _require_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        self._released += hold.amount
        self._reserved_open -= hold.amount
        hold.closed = True
        return self._record("release", step_id, hold.amount)

    # ----- helpers -------------------------------------------------------

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if hold.closed:
            raise LedgerError(f"cannot {action} step {step_id!r}: already closed")
        return hold

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance_after=snap,
            )
        )
        return snap
