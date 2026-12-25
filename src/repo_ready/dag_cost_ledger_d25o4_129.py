"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap.  Each step first
places a *hold* (reservation) for its expected cost, then is either *settled*
with its actual charge or *released* without charge.

Rules
-----
* All money is :class:`decimal.Decimal`; floats and non-finite values are
  rejected.  Inputs are rounded half-up to whole cents on entry.
* ``reserve`` refuses a hold that would push ``reserved + settled`` past the
  cap, refuses negative amounts and refuses a second reservation for a step id
  that was ever reserved before.
* ``settle`` accepts a step's actual charge only while the step is open
  (reserved and not yet settled or released).

  - A charge at or below its hold is accepted; the unused remainder of the
    hold is released back to the budget (partial refund).
  - A charge above its hold is accepted only if the free budget (cap minus all
    other open holds minus all settled charges) covers the excess.  Otherwise
    it is refused and the ledger is left unchanged.  Accepted excess is
    counted in ``settled`` and tracked separately as ``excess``.
* ``release`` cancels an open hold without any charge.

Reconciliation identity, which holds after every step::

    holds + excess == settled + released + on_hold

where ``holds`` is the sum of every hold ever placed, ``settled`` the sum of
all actual charges, ``released`` the sum of all refunded remainders and
``on_hold`` the sum of currently open holds.

Balance snapshots are ``cap``, ``reserved`` (open holds), ``settled`` and
``available = cap - reserved - settled``.  Every state change appends one
ordered :class:`AuditEntry`.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

Amount = Union[Decimal, int]


class LedgerError(ValueError):
    """Raised for refused operations; the ledger state is left unchanged."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    event: str  # "reserve" | "settle" | "release"
    step_id: str
    amount_usd: Decimal
    excess_usd: Decimal
    available_after_usd: Decimal


@dataclass(frozen=True)
class Reconciliation:
    holds_usd: Decimal
    excess_usd: Decimal
    settled_usd: Decimal
    released_usd: Decimal
    on_hold_usd: Decimal
    difference_usd: Decimal

    @property
    def balanced(self) -> bool:
        return self.difference_usd == ZERO


def _to_cents(value: Amount, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise LedgerError(f"{name} must be a Decimal or int, got {type(value).__name__}")
    if isinstance(value, int):
        value = Decimal(value)
    if not value.is_finite():
        raise LedgerError(f"{name} must be finite")
    try:
        return value.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:  # pragma: no cover - extreme exponents
        raise LedgerError(f"{name} cannot be rounded to cents") from exc


def _non_negative(value: Amount, name: str) -> Decimal:
    cents = _to_cents(value, name)
    if cents < ZERO:
        raise LedgerError(f"{name} must not be negative")
    return cents


@dataclass
class _Step:
    hold: Decimal
    state: str = "reserved"  # "reserved" | "settled" | "released"
    settled: Decimal = ZERO
    excess: Decimal = ZERO
    released: Decimal = ZERO


@dataclass
class WorkflowCostLedger:
    workflow_cap_usd: Amount
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False)
    _audit: list[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._cap = _non_negative(self.workflow_cap_usd, "workflow_cap_usd")

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")

    def _sum(self, attr: str, state: str | None = None) -> Decimal:
        total = ZERO
        for step in self._steps.values():
            if state is None or step.state == state:
                total += getattr(step, attr)
        return total

    def _reserved(self) -> Decimal:
        return self._sum("hold", "reserved")

    def _settled(self) -> Decimal:
        return self._sum("settled")

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    def _log(self, event: str, step_id: str, amount: Decimal, excess: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                event=event,
                step_id=step_id,
                amount_usd=amount,
                excess_usd=excess,
                available_after_usd=self._available(),
            )
        )

    def _open_step(self, step_id: str, action: str) -> _Step:
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    # -- transitions ---------------------------------------------------------
    def reserve(self, step_id: str, amount_usd: Amount) -> None:
        self._check_step_id(step_id)
        hold = _non_negative(amount_usd, "amount_usd")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise LedgerError(
                f"reservation {hold} for {step_id!r} exceeds available budget {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._log("reserve", step_id, hold, ZERO)

    def settle(self, step_id: str, actual_usd: Amount) -> None:
        step = self._open_step(step_id, "settle")
        actual = _non_negative(actual_usd, "actual_usd")
        if actual <= step.hold:
            excess = ZERO
            refund = step.hold - actual
        else:
            excess = actual - step.hold
            refund = ZERO
            # Budget not counting this step's own hold; excess must fit in the
            # free part of it, i.e. the actual charge must fit in that budget.
            if excess > self._available():
                raise LedgerError(
                    f"charge {actual} for {step_id!r} exceeds hold {step.hold} by {excess}, "
                    f"but only {self._available()} of free budget remains"
                )
        step.state = "settled"
        step.settled = actual
        step.excess = excess
        step.released = refund
        self._log("settle", step_id, actual, excess)

    def release(self, step_id: str) -> None:
        step = self._open_step(step_id, "release")
        step.state = "released"
        step.released = step.hold
        self._log("release", step_id, step.hold, ZERO)

    # -- reporting -----------------------------------------------------------
    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def reconcile(self) -> Reconciliation:
        holds = self._sum("hold")
        excess = self._sum("excess")
        settled = self._settled()
        released = self._sum("released")
        on_hold = self._reserved()
        difference = (holds + excess) - (settled + released + on_hold)
        return Reconciliation(
            holds_usd=holds,
            excess_usd=excess,
            settled_usd=settled,
            released_usd=released,
            on_hold_usd=on_hold,
            difference_usd=difference,
        )
