"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow gets a budget cap.  Each step reserves a hold before it runs, and
settles with its actual charge afterwards.  The ledger keeps every amount as
:class:`decimal.Decimal`, rounded half-up to cents; floats are rejected.

Lifecycle of a step::

    reserve(step, hold)  -> open hold, counted as reserved
    settle(step, actual) -> hold closed; actual is charged as settled and the
                            remainder (hold - actual) is released as a refund
    release(step)        -> open hold closed without any charge (full refund)

Budget rules
------------
* ``reserve`` is refused when the hold exceeds the free budget
  ``cap - reserved - settled``.
* ``settle`` with ``actual <= hold`` always succeeds; the difference is released.
* ``settle`` with ``actual > hold`` is accepted only when the excess
  ``actual - hold`` fits in the free budget at that moment (the free budget
  counts this step's own hold as free).  Otherwise it is refused and the
  ledger is left unchanged.  Accepted excess is tracked as ``excess`` so the
  reconciliation identity still holds::

      holds + excess = settled + released + on_hold

* Refused operations raise :class:`LedgerError` and do not change state or
  the audit log.

Snapshots report ``cap``, ``reserved`` (open holds), ``settled`` and
``available = cap - reserved - settled``.  The audit log records successful
transitions only, in order, with a sequence number starting at 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0")


class LedgerError(ValueError):
    """Raised for refused or invalid ledger operations."""


def _money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _amount(name: str, value: object) -> Decimal:
    number = _money(name, value)
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    return number


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError("step_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at one point in time (all values in cents)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition."""

    seq: int
    event: str  # "reserve", "settle" or "release"
    step_id: str
    amount: Decimal  # hold for reserve/release, actual charge for settle
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


@dataclass(frozen=True)
class Reconciliation:
    """Both sides of the identity ``holds + excess = settled + released + on_hold``."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def left(self) -> Decimal:
        return self.holds + self.excess

    @property
    def right(self) -> Decimal:
        return self.settled + self.released + self.on_hold

    @property
    def balanced(self) -> bool:
        return self.left == self.right


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  Create with its cap in USD."""

    workflow_cap_usd: Decimal
    _holds: dict[str, Decimal] = field(default_factory=dict, init=False, repr=False)
    _open: dict[str, Decimal] = field(default_factory=dict, init=False, repr=False)
    _seen: set[str] = field(default_factory=set, init=False, repr=False)
    _settled: Decimal = field(default=_ZERO, init=False, repr=False)
    _released: Decimal = field(default=_ZERO, init=False, repr=False)
    _excess: Decimal = field(default=_ZERO, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = _amount("workflow_cap_usd", self.workflow_cap_usd)

    # -- state -------------------------------------------------------------

    @property
    def reserved(self) -> Decimal:
        return sum(self._open.values(), _ZERO)

    @property
    def free(self) -> Decimal:
        """Budget not yet reserved or settled."""
        return self.workflow_cap_usd - self.reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=self.reserved,
            settled=self._settled,
            available=self.free,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        return Reconciliation(
            holds=sum(self._holds.values(), _ZERO),
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            on_hold=self.reserved,
        )

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: object, hold: object) -> BalanceSnapshot:
        step = _step_id(step_id)
        amount = _amount("hold", hold)
        if step in self._seen:
            raise LedgerError(f"step {step!r} already has a reservation")
        if amount > self.free:
            raise LedgerError(
                f"hold {amount} for step {step!r} exceeds available budget {self.free}"
            )
        self._seen.add(step)
        self._holds[step] = amount
        self._open[step] = amount
        self._append("reserve", step, amount)
        return self.snapshot()

    def settle(self, step_id: object, actual: object) -> BalanceSnapshot:
        step = _step_id(step_id)
        charge = _amount("actual", actual)
        if step not in self._open:
            raise LedgerError(f"step {step!r} has no open reservation to settle")
        hold = self._open[step]
        released = _ZERO
        excess = _ZERO
        if charge <= hold:
            released = hold - charge
        else:
            excess = charge - hold
            # self.free already treats this step's hold as reserved, so the
            # excess must fit in the free budget as it stands.
            if excess > self.free:
                raise LedgerError(
                    f"charge {charge} for step {step!r} exceeds hold {hold} by {excess}, "
                    f"more than the free budget {self.free}"
                )
        del self._open[step]
        self._settled += charge
        self._released += released
        self._excess += excess
        self._append("settle", step, charge, released=released, excess=excess)
        return self.snapshot()

    def release(self, step_id: object) -> BalanceSnapshot:
        step = _step_id(step_id)
        if step not in self._open:
            raise LedgerError(f"step {step!r} has no open reservation to release")
        hold = self._open.pop(step)
        self._released += hold
        self._append("release", step, hold, released=hold)
        return self.snapshot()

    # -- internals ---------------------------------------------------------

    def _append(
        self,
        event: str,
        step: str,
        amount: Decimal,
        *,
        released: Decimal = _ZERO,
        excess: Decimal = _ZERO,
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                event=event,
                step_id=step,
                amount=amount,
                released=released,
                excess=excess,
            )
        )
