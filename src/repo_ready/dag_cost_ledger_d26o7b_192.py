"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a workflow budget cap.  Each step
first reserves a hold, then is either settled with its actual charge or
released in full.

Invariants
----------
* ``reserved + settled <= cap`` at all times (over-commit is refused).
* A settled charge at or below its hold refunds the remainder as ``released``.
* A settled charge above its hold is accepted only when the free budget
  (``cap - reserved_by_other_open_steps - settled``) covers the excess.  The
  excess is recorded per step and reconciled explicitly::

      holds_total + excess_total == settled_total + released_total + on_hold_total

All amounts are :class:`decimal.Decimal` rounded half-up to cents.  Floats,
non-finite values, and negative amounts are rejected.  Only the standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "DuplicateStepError",
    "UnknownStepError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative decimal value."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation in this ledger."""


class UnknownStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the requested operation."""


def to_cents(value: AmountInput) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    Floats are rejected because they cannot represent cent amounts exactly.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidAmountError(f"amount must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except (InvalidOperation, ValueError) as exc:
            raise InvalidAmountError(f"invalid decimal amount: {value!r}") from exc
    else:
        raise InvalidAmountError(f"unsupported amount type: {type(value).__name__}")
    if not dec.is_finite():
        raise InvalidAmountError("amount must be finite")
    if dec < 0:
        raise InvalidAmountError(f"amount must not be negative: {dec}")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in the order it happened."""

    seq: int
    action: str  # "reserve", "settle", or "release"
    step_id: str
    amount: Decimal  # hold amount for reserve/release, charge amount for settle
    released: Decimal  # refund returned to the budget by this entry
    excess: Decimal  # charge above hold accepted by this entry


@dataclass(frozen=True)
class ReconciliationReport:
    """Totals and the balance check ``holds + excess == settled + released + on_hold``."""

    holds_total: Decimal
    excess_total: Decimal
    settled_total: Decimal
    released_total: Decimal
    on_hold_total: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: str = "open"  # "open", "settled", or "released"
    charged: Decimal = ZERO
    released: Decimal = ZERO
    excess: Decimal = ZERO


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow. Construct with the workflow cap in USD."""

    workflow_cap_usd: AmountInput
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._cap = to_cents(self.workflow_cap_usd)

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _get_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step {step_id!r} has no reservation")
        return step

    def _sum(self, attr: str, state: str | None = None) -> Decimal:
        total = ZERO
        for step in self._steps.values():
            if state is not None and step.state != state:
                continue
            total += getattr(step, attr)
        return total

    def _reserved(self) -> Decimal:
        return self._sum("hold", "open")

    def _settled(self) -> Decimal:
        return self._sum("charged", "settled")

    def _append(self, action: str, step_id: str, amount: Decimal,
                released: Decimal = ZERO, excess: Decimal = ZERO) -> None:
        self._log.append(AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
        ))

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount: AmountInput) -> BalanceSnapshot:
        """Place a hold for ``step_id``. Refused if it would exceed the cap."""
        step_id = self._check_step_id(step_id)
        hold = to_cents(amount)
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        committed = self._reserved() + self._settled()
        if committed + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {step_id!r} exceeds cap {self._cap} "
                f"(committed {committed})"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._append("reserve", step_id, hold)
        return self.snapshot()

    def settle(self, step_id: str, charged: AmountInput) -> BalanceSnapshot:
        """Settle an open step with its actual charge, refunding any remainder."""
        step_id = self._check_step_id(step_id)
        step = self._get_step(step_id)
        if step.state != "open":
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state}")
        cost = to_cents(charged)
        if cost <= step.hold:
            released = step.hold - cost
            excess = ZERO
        else:
            released = ZERO
            excess = cost - step.hold
            # Free budget excludes this step's own hold, which is being consumed.
            other_reserved = self._reserved() - step.hold
            if other_reserved + self._settled() + cost > self._cap:
                raise OverBudgetError(
                    f"charge {cost} for {step_id!r} exceeds hold {step.hold} "
                    f"and free budget does not cover excess {excess}"
                )
        step.state = "settled"
        step.charged = cost
        step.released = released
        step.excess = excess
        self._append("settle", step_id, cost, released=released, excess=excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release the full hold of an open step without any charge."""
        step_id = self._check_step_id(step_id)
        step = self._get_step(step_id)
        if step.state != "open":
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state}")
        step.state = "released"
        step.released = step.hold
        self._append("release", step_id, step.hold, released=step.hold)
        return self.snapshot()

    # -- reporting ---------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str:
        return self._get_step(step_id).state

    def reconcile(self) -> ReconciliationReport:
        holds = self._sum("hold")
        excess = self._sum("excess")
        settled = self._sum("charged", "settled")
        released = self._sum("released")
        on_hold = self._reserved()
        return ReconciliationReport(
            holds_total=holds,
            excess_total=excess,
            settled_total=settled,
            released_total=released,
            on_hold_total=on_hold,
            balanced=(holds + excess == settled + released + on_hold),
        )
