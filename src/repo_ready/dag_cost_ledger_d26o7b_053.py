"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step reserves a hold before it runs, and
later settles (charges its actual cost) or releases (cancels) the hold.

Balances
--------
::

    reserved  = sum of open holds
    settled   = sum of settled charges
    available = cap - reserved - settled

Settlement rules for a step with hold ``H`` and charge ``C``:

* ``C <= H``: the hold is consumed by ``C`` and the remainder ``H - C`` is
  released back to the budget (a partial refund on settlement).
* ``C > H``: the overage ``C - H`` is accepted only if it fits in the free
  budget (``available``, measured while the step's own hold still counts).
  Otherwise the settlement is refused and the ledger is unchanged. An accepted
  overage is recorded as ``excess``.

Reconciliation invariant, checked after every operation::

    holds_total + excess = settled + released + on_hold

where ``holds_total`` is the sum of every hold ever reserved, ``released`` is
the sum of all released remainders (including full releases), and ``on_hold``
is the sum of open holds.

Amounts are :class:`decimal.Decimal` values rounded half-up to cents on entry.
Floats are rejected so results are exact and deterministic. Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "DuplicateStepError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "ReconciliationError",
    "UnreservedStepError",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class OverBudgetError(LedgerError):
    """A reservation or overage would exceed the workflow cap."""


class DuplicateStepError(LedgerError):
    """A step id was reserved more than once."""


class UnreservedStepError(LedgerError):
    """An operation referenced a step that has no open reservation."""


class ReconciliationError(LedgerError):
    """The ledger invariant does not hold."""


def _to_cents(value: AmountInput, name: str) -> Decimal:
    """Convert ``value`` to a Decimal quantized to cents (half-up)."""
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(value)
        except InvalidOperation as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all quantized to cents."""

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
    """One successful ledger operation, in the order it was applied."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal  # reserve: hold; settle: charge; release: released hold
    released: Decimal  # remainder returned to budget by this operation
    excess: Decimal  # overage accepted by this operation
    balance: BalanceSnapshot


@dataclass(frozen=True)
class ReconciliationReport:
    holds_total: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds_total + self.excess == self.settled + self.released + self.on_hold


@dataclass
class _Hold:
    amount: Decimal
    state: str  # "open" | "settled" | "released"


@dataclass
class DagCostLedger:
    """Budget ledger for one workflow."""

    workflow_cap_usd: AmountInput
    _cap: Decimal = field(init=False)
    _holds: dict[str, _Hold] = field(default_factory=dict, init=False, repr=False)
    _settled: Decimal = field(default=ZERO, init=False)
    _released: Decimal = field(default=ZERO, init=False)
    _excess: Decimal = field(default=ZERO, init=False)
    _audit: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        cap = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")
        if cap < ZERO:
            raise LedgerError("workflow_cap_usd must not be negative")
        self._cap = cap

    # -- derived balances -------------------------------------------------

    @property
    def reserved(self) -> Decimal:
        total = ZERO
        for hold in self._holds.values():
            if hold.state == "open":
                total += hold.amount
        return total

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self._settled,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    # -- operations -------------------------------------------------------

    def reserve(self, step_id: str, amount: AmountInput) -> AuditEntry:
        """Place a hold for ``step_id``. Refused if it exceeds the free budget."""
        self._check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if hold < ZERO:
            raise LedgerError("reservation amount must not be negative")
        if step_id in self._holds:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise OverBudgetError(
                f"reservation {hold} exceeds available {self.available} for step {step_id!r}"
            )
        self._holds[step_id] = _Hold(amount=hold, state="open")
        return self._record("reserve", step_id, hold, ZERO, ZERO)

    def settle(self, step_id: str, charge: AmountInput) -> AuditEntry:
        """Charge the actual cost of an open step and close its hold.

        A charge below the hold releases the remainder. A charge above the hold
        is accepted only when the overage fits in the free budget; otherwise
        :class:`OverBudgetError` is raised and nothing changes.
        """
        hold = self._open_hold(step_id)
        cost = _to_cents(charge, "charge")
        if cost < ZERO:
            raise LedgerError("charge must not be negative")

        released = ZERO
        excess = ZERO
        if cost <= hold.amount:
            released = hold.amount - cost
        else:
            excess = cost - hold.amount
            # available already counts this hold as reserved, so the overage
            # must fit in what is genuinely free.
            if excess > self.available:
                raise OverBudgetError(
                    f"charge {cost} for step {step_id!r} exceeds hold {hold.amount} "
                    f"by {excess}, more than available {self.available}"
                )

        hold.state = "settled"
        self._settled += cost
        self._released += released
        self._excess += excess
        return self._record("settle", step_id, cost, released, excess)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel an open step, returning its full hold to the budget."""
        hold = self._open_hold(step_id)
        hold.state = "released"
        self._released += hold.amount
        return self._record("release", step_id, hold.amount, hold.amount, ZERO)

    def reconcile(self) -> ReconciliationReport:
        """Return the invariant components; raise if they do not balance."""
        holds_total = ZERO
        for hold in self._holds.values():
            holds_total += hold.amount
        report = ReconciliationReport(
            holds_total=holds_total,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            on_hold=self.reserved,
        )
        if not report.balanced:
            raise ReconciliationError(
                f"ledger does not reconcile: holds {holds_total} + excess {self._excess} "
                f"!= settled {self._settled} + released {self._released} + on hold {report.on_hold}"
            )
        return report

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _open_hold(self, step_id: str) -> _Hold:
        self._check_step_id(step_id)
        hold = self._holds.get(step_id)
        if hold is None:
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        if hold.state != "open":
            raise UnreservedStepError(f"step {step_id!r} is already {hold.state}")
        return hold

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
