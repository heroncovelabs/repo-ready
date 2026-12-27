"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` holds a workflow budget cap.  Each step reserves
a hold before it runs, then either settles with its actual charge or is
released.

Rules
-----
* Every amount must be a :class:`decimal.Decimal`, finite, and non-negative.
  The sign is checked on the value as given, before rounding, so ``-0.004``
  is refused (rounding it first would produce ``-0.00``, which passes).
* Accepted amounts are rounded half-up to whole cents.
* A hold is accepted only if ``open holds + settled + hold <= cap``.
* Settling with a charge ``C`` against a hold ``H``:

  - ``C <= H``: the charge is settled and ``H - C`` is released back.
  - ``C > H``: the excess ``C - H`` is accepted only if the free budget
    (``cap - open holds - settled`` before this step) covers it; otherwise
    :class:`BudgetExceededError` is raised and nothing changes.

* Reconciliation: ``holds + excess == settled + released + still on hold``.
  Every step contributes to both sides, so the equation holds after any
  sequence of accepted operations.

Snapshots and the audit log are deterministic: amounts are rendered as
fixed two-decimal strings and log entries are numbered in order.  Only the
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BudgetExceededError",
    "BalanceSnapshot",
    "DuplicateStepError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationReport",
    "StepState",
    "UnknownStepError",
    "WorkflowCostLedger",
]

_CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative Decimal."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation in this ledger."""


class UnknownStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the requested operation."""


class StepState(str, Enum):
    HELD = "held"
    SETTLED = "settled"
    RELEASED = "released"


def _cents(value: object, name: str) -> Decimal:
    """Validate the sign on the raw value, then round half-up to cents."""
    if not isinstance(value, Decimal):
        raise InvalidAmountError(f"{name} must be a Decimal, got {type(value).__name__}")
    if not value.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if value < 0:
        raise InvalidAmountError(f"{name} must not be negative")
    try:
        return value.quantize(_CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise InvalidAmountError(f"{name} is too large to represent in cents") from exc


def _fmt(value: Decimal) -> str:
    return f"{value:.2f}"


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time; all values are cent-quantized."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": _fmt(self.cap),
            "reserved": _fmt(self.reserved),
            "settled": _fmt(self.settled),
            "available": _fmt(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, numbered in order from 1."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal
    excess: Decimal = Decimal("0.00")

    def as_dict(self) -> dict[str, str | int]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": _fmt(self.amount),
            "excess": _fmt(self.excess),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


@dataclass
class _Step:
    hold: Decimal
    state: StepState = StepState.HELD
    charge: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger for one workflow.

    Use :meth:`reserve` before a step runs, then :meth:`settle` with its actual
    charge or :meth:`release` to drop the hold.
    """

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        self._cap = _cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps = {}
        self._log = []

    # -- derived balances -------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    def _reserved(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.state is StepState.HELD),
            Decimal("0.00"),
        )

    def _settled(self) -> Decimal:
        return sum((s.charge for s in self._steps.values()), Decimal("0.00"))

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def state_of(self, step_id: str) -> StepState:
        return self._get(step_id).state

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> ReconciliationReport:
        zero = Decimal("0.00")
        holds = sum((s.hold for s in self._steps.values()), zero)
        excess = sum((s.excess for s in self._steps.values()), zero)
        released = sum((s.released for s in self._steps.values()), zero)
        still = self._reserved()
        return ReconciliationReport(
            holds=holds,
            excess=excess,
            settled=self._settled(),
            released=released,
            still_on_hold=still,
        )

    # -- operations -------------------------------------------------------

    def reserve(self, step_id: str, hold: Decimal) -> BalanceSnapshot:
        self._check_step_id(step_id)
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        amount = _cents(hold, "hold")
        snap = self.snapshot()
        if amount > snap.available:
            raise BudgetExceededError(
                f"hold {_fmt(amount)} for step {step_id!r} exceeds available {_fmt(snap.available)}"
            )
        self._steps[step_id] = _Step(hold=amount)
        self._append("reserve", step_id, amount)
        return self.snapshot()

    def settle(self, step_id: str, charge: Decimal) -> BalanceSnapshot:
        step = self._get(step_id)
        if step.state is not StepState.HELD:
            raise InvalidTransitionError(
                f"step {step_id!r} is {step.state.value}, cannot settle"
            )
        amount = _cents(charge, "charge")
        # Budget free for this step: the cap minus other open holds and all
        # settled charges. This step's own hold is not counted against it.
        free = self._cap - (self._reserved() - step.hold) - self._settled()
        excess = amount - step.hold if amount > step.hold else Decimal("0.00")
        if amount > free:
            raise BudgetExceededError(
                f"charge {_fmt(amount)} for step {step_id!r} exceeds free budget "
                f"{_fmt(free)} (hold {_fmt(step.hold)}, excess {_fmt(excess)})"
            )
        released = step.hold - amount if amount < step.hold else Decimal("0.00")
        step.state = StepState.SETTLED
        step.charge = amount
        step.excess = excess
        step.released = released
        self._append("settle", step_id, amount, excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        step = self._get(step_id)
        if step.state is not StepState.HELD:
            raise InvalidTransitionError(
                f"step {step_id!r} is {step.state.value}, cannot release"
            )
        step.state = StepState.RELEASED
        step.released = step.hold
        self._append("release", step_id, step.hold)
        return self.snapshot()

    # -- helpers ----------------------------------------------------------

    def _get(self, step_id: str) -> _Step:
        self._check_step_id(step_id)
        try:
            return self._steps[step_id]
        except KeyError:
            raise UnknownStepError(f"step {step_id!r} has no reservation") from None

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _append(
        self, action: str, step_id: str, amount: Decimal, excess: Decimal = Decimal("0.00")
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                excess=excess,
            )
        )
