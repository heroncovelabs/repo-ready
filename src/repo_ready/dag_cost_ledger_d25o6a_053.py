"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD.  Each step reserves a hold before it runs,
then settles with its actual charge, which releases any unused remainder back
to the budget.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``.  Floats and strings are rejected.  Negative amounts are
  rejected (checked before rounding, so ``-0.001`` is rejected).
* ``reserve`` refuses a hold larger than the available budget.
* ``settle`` accepts a charge at or below its hold; the remainder is released.
* ``settle`` with a charge above its hold (an *overrun*) is accepted only when
  the excess fits in the free budget (``available`` before settlement, which
  still counts this step's hold).  The excess is recorded so reconciliation
  stays balanced.
* A step can be reserved once and settled once.  Settling an unreserved or
  already-settled step, and reserving a step twice, are refused.

Reconciliation identity (always holds when the ledger is consistent)::

    holds + overrun = settled + released + open_holds

Snapshots and audit entries are plain values with deterministic string forms.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

__all__ = [
    "AuditEntry",
    "BudgetExceededError",
    "CostLedger",
    "DuplicateStepError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "Reconciliation",
    "ReconciliationError",
    "Snapshot",
    "to_cents",
]

_CENT = Decimal("0.01")


class LedgerError(Exception):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError, ValueError):
    """An amount is not a finite, non-negative Decimal/int."""


class BudgetExceededError(LedgerError):
    """A hold or overrun would push committed spend past the workflow cap."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid in the step's current state."""


class ReconciliationError(LedgerError):
    """The ledger totals do not satisfy the reconciliation identity."""


def to_cents(value: object, *, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal quantized to cents.

    Accepts ``Decimal`` or ``int`` (not ``bool``).  Rounds half-up to cents.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise InvalidAmountError(
            f"{name} must be a Decimal or int, got {type(value).__name__}"
        )
    amount = Decimal(value)
    if not amount.is_finite():
        raise InvalidAmountError(f"{name} must be finite")
    if amount < 0:
        raise InvalidAmountError(f"{name} must not be negative")
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


def _fmt(value: Decimal) -> str:
    return f"{value:.2f}"


@dataclass(frozen=True)
class Snapshot:
    """Balance state of the workflow at one point in time."""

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
    """One successful ledger transition, in the order it happened."""

    seq: int
    action: str
    step_id: str | None
    amount: Decimal
    snapshot: Snapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": _fmt(self.amount),
            "snapshot": self.snapshot.as_dict(),
        }


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to check ``holds + overrun = settled + released + open_holds``."""

    holds: Decimal
    overrun: Decimal
    settled: Decimal
    released: Decimal
    open_holds: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.overrun == self.settled + self.released + self.open_holds


@dataclass
class _Step:
    hold: Decimal
    settled: Decimal | None = None


@dataclass
class CostLedger:
    """Budget ledger for one workflow.

    ``workflow_cap_usd`` is the cap.  Use :meth:`reserve` and :meth:`settle`
    for each step.  Every successful transition appends to :attr:`audit_log`.
    """

    workflow_cap_usd: Decimal
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _audit: list[AuditEntry] = field(default_factory=list, init=False, repr=False)
    _holds_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _overrun_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _settled_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _released_total: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _reserved: Decimal = field(default=Decimal("0.00"), init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = to_cents(self.workflow_cap_usd, name="workflow_cap_usd")
        self._log("open", None, self.workflow_cap_usd)

    # -- state -----------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self.workflow_cap_usd

    @property
    def reserved(self) -> Decimal:
        """Sum of holds on steps that are not yet settled."""
        return self._reserved

    @property
    def settled(self) -> Decimal:
        """Sum of actual charges on settled steps."""
        return self._settled_total

    @property
    def available(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved - self._settled_total

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> Snapshot:
        return Snapshot(
            cap=self.cap,
            reserved=self.reserved,
            settled=self.settled,
            available=self.available,
        )

    def step_state(self, step_id: str) -> str:
        """Return ``"unreserved"``, ``"reserved"`` or ``"settled"``."""
        step = self._steps.get(step_id)
        if step is None:
            return "unreserved"
        return "settled" if step.settled is not None else "reserved"

    # -- transitions -----------------------------------------------------
    def reserve(self, step_id: str, amount: object) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``."""
        _check_step_id(step_id)
        hold = to_cents(amount, name="hold")
        if step_id in self._steps:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise BudgetExceededError(
                f"hold {_fmt(hold)} for step {step_id!r} exceeds available "
                f"{_fmt(self.available)}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._holds_total += hold
        return self._log("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> list[AuditEntry]:
        """Settle ``step_id`` with its actual charge.

        Returns the audit entries written, in order: ``settle``, then
        ``release`` if part of the hold was returned, or ``overrun`` if the
        charge exceeded the hold.
        """
        _check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"step {step_id!r} is unreserved")
        if step.settled is not None:
            raise InvalidTransitionError(f"step {step_id!r} is already settled")
        charge = to_cents(actual, name="actual")
        excess = charge - step.hold
        if excess > 0 and excess > self.available:
            raise BudgetExceededError(
                f"overrun {_fmt(excess)} for step {step_id!r} exceeds free budget "
                f"{_fmt(self.available)}"
            )

        entries = []
        step.settled = charge
        self._reserved -= step.hold
        self._settled_total += charge
        entries.append(self._log("settle", step_id, charge))
        if excess > 0:
            self._overrun_total += excess
            entries.append(self._log("overrun", step_id, excess))
        elif excess < 0:
            refund = -excess
            self._released_total += refund
            entries.append(self._log("release", step_id, refund))
        return entries

    # -- reconciliation --------------------------------------------------
    def reconcile(self) -> Reconciliation:
        """Return the reconciliation totals and whether they balance."""
        return Reconciliation(
            holds=self._holds_total,
            overrun=self._overrun_total,
            settled=self._settled_total,
            released=self._released_total,
            open_holds=self._reserved,
        )

    def assert_reconciled(self) -> Reconciliation:
        """Return :meth:`reconcile` or raise :class:`ReconciliationError`."""
        rec = self.reconcile()
        if not rec.balanced:
            raise ReconciliationError(
                f"holds {_fmt(rec.holds)} + overrun {_fmt(rec.overrun)} != "
                f"settled {_fmt(rec.settled)} + released {_fmt(rec.released)} "
                f"+ open {_fmt(rec.open_holds)}"
            )
        return rec

    # -- internals -------------------------------------------------------
    def _log(self, action: str, step_id: str | None, amount: Decimal) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
        return entry


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str) or not step_id:
        raise InvalidTransitionError("step_id must be a non-empty string")
