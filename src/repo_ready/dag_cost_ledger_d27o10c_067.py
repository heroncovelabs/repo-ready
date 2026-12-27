"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap.  Each step
reserves a hold before it runs, then is either settled with its actual charge
or released entirely.

Rules
-----
* All money is :class:`decimal.Decimal`.  Floats are rejected.  Every amount
  is checked for sign on its exact value *before* rounding, then rounded
  half-up to cents.  ``-0.004`` is therefore refused, not rounded to ``-0.00``.
* ``reserved`` is the sum of open holds, ``settled`` the sum of actual charges.
  ``available = cap - reserved - settled`` and it is never negative.
* A reservation is refused if it exceeds ``available``.
* Settling charges ``C`` against a hold ``H``:
    - ``C <= H``: the remainder ``H - C`` is released back to the budget.
    - ``C > H``: the excess ``C - H`` is accepted only if the free budget
      (``available``, which excludes the step's own hold) covers it.  The
      excess is recorded as ``excess``.  Otherwise the settlement is refused.
* Reconciliation invariant at all times::

      holds_total + excess = settled + released + open_holds

  where ``holds_total`` is the sum of every hold ever reserved.
* Refused operations raise :class:`LedgerError` and leave state unchanged.
  Only accepted operations are written to the audit log.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, invalid transitions, or over-budget requests."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    event: str  # "reserve" | "settle" | "release"
    step_id: str
    amount_usd: Decimal
    excess_usd: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport:
    holds_total_usd: Decimal
    excess_usd: Decimal
    settled_usd: Decimal
    released_usd: Decimal
    open_holds_usd: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: str = "reserved"  # "reserved" | "settled" | "released"


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  ``workflow_cap_usd`` is the hard cap."""

    workflow_cap_usd: Decimal
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _audit: list[AuditEntry] = field(default_factory=list, init=False, repr=False)
    _holds_total: Decimal = field(default=_ZERO, init=False, repr=False)
    _excess: Decimal = field(default=_ZERO, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _released: Decimal = field(default=_ZERO, init=False, repr=False)
    _reserved: Decimal = field(default=_ZERO, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = _money("workflow_cap_usd", self.workflow_cap_usd)

    # ----- transitions -------------------------------------------------

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        sid = _step_id(step_id)
        amount = _money("amount_usd", amount_usd)
        if sid in self._steps:
            raise LedgerError(f"step {sid!r} already reserved")
        if amount > self.snapshot().available_usd:
            raise LedgerError(
                f"reservation {amount} for {sid!r} exceeds available budget"
            )
        self._steps[sid] = _Step(hold=amount)
        self._holds_total += amount
        self._reserved += amount
        return self._record("reserve", sid, amount, _ZERO)

    def settle(self, step_id: str, charged_usd: object) -> BalanceSnapshot:
        """Settle an open hold with the actual ``charged_usd``."""
        sid = _step_id(step_id)
        charge = _money("charged_usd", charged_usd)
        step = self._open_step(sid, "settle")
        excess = _ZERO
        if charge > step.hold:
            excess = charge - step.hold
            if excess > self.snapshot().available_usd:
                raise LedgerError(
                    f"charge {charge} for {sid!r} exceeds hold {step.hold} "
                    "and the free budget does not cover the excess"
                )
            self._excess += excess
        else:
            self._released += step.hold - charge
        self._reserved -= step.hold
        self._settled += charge
        step.state = "settled"
        return self._record("settle", sid, charge, excess)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release an open hold in full without any charge."""
        sid = _step_id(step_id)
        step = self._open_step(sid, "release")
        self._reserved -= step.hold
        self._released += step.hold
        step.state = "released"
        return self._record("release", sid, step.hold, _ZERO)

    # ----- queries -----------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        """Current balances.  ``available = cap - reserved - settled``."""
        return BalanceSnapshot(
            cap_usd=self.workflow_cap_usd,
            reserved_usd=self._reserved,
            settled_usd=self._settled,
            available_usd=self.workflow_cap_usd - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def reconcile(self) -> ReconciliationReport:
        """Check ``holds + excess = settled + released + open holds``."""
        open_holds = self._reserved
        left = self._holds_total + self._excess
        right = self._settled + self._released + open_holds
        return ReconciliationReport(
            holds_total_usd=self._holds_total,
            excess_usd=self._excess,
            settled_usd=self._settled,
            released_usd=self._released,
            open_holds_usd=open_holds,
            balanced=left == right,
        )

    # ----- internals ---------------------------------------------------

    def _open_step(self, sid: str, action: str) -> _Step:
        step = self._steps.get(sid)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {sid!r}")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {sid!r}: already {step.state}")
        return step

    def _record(self, event: str, sid: str, amount: Decimal, excess: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                event=event,
                step_id=sid,
                amount_usd=amount,
                excess_usd=excess,
                snapshot=snap,
            )
        )
        return snap


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError("step_id must be a non-empty string")
    return value


def _money(name: str, value: object) -> Decimal:
    """Convert to a non-negative Decimal rounded half-up to cents.

    The sign is checked on the exact value before rounding.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        exact = Decimal(value)
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not exact.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    if exact < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return exact.quantize(_CENT, rounding=ROUND_HALF_UP)
