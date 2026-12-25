"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget cap in USD.  Each step first
places a reservation hold for its estimated cost (:meth:`CostLedger.reserve`);
the step is later either settled with its actual cost, which releases any
remainder of the hold as a refund (:meth:`CostLedger.settle`), or cancelled
without charge (:meth:`CostLedger.release`).

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are rejected because they cannot represent cents
exactly.  Accepted inputs are ``Decimal``, ``int`` and ``str`` values.

Invariants enforced by the ledger:

- ``reserved + settled <= cap`` at all times (over-budget refusal);
- a step can be reserved only once;
- only a reserved step can be settled or released;
- a settled charge never exceeds its reservation.

:meth:`CostLedger.snapshot` returns the balances ``cap``, ``reserved``,
``settled``, ``released`` and ``available`` (``cap - reserved - settled``).
Every mutation appends an :class:`AuditEntry` with a sequence number, so
:meth:`CostLedger.reconcile` can replay the log and check the live balances.

Pure standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "StepHold",
]

CENT = Decimal("0.01")

_ZERO = Decimal("0.00")

#: Step states.
RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


@dataclass(frozen=True)
class StepHold:
    """A step's reservation; ``actual`` is set once the step is settled."""

    step: str
    amount: Decimal
    state: str
    actual: Decimal | None = None


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances in USD, all quantized to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger mutation.

    ``action`` is ``"reserve"``, ``"settle"`` or ``"release"``.  ``amount`` is
    the step's reservation; ``actual`` is the settled charge (``None`` unless
    settling) and ``released`` is the amount returned to the budget.
    """

    seq: int
    action: str
    step: str
    amount: Decimal
    actual: Decimal | None
    released: Decimal


def _money(value: object, field: str) -> Decimal:
    """Parse a non-negative USD amount and quantize it to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError(
            f"{field} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is too large: {value!r}") from None


def _step_name(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise ValueError(f"step must be a non-empty string, got {step!r}")
    return step.strip()


class CostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, StepHold] = {}
        self._log: list[AuditEntry] = []

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order the mutations happened."""
        return tuple(self._log)

    def hold(self, step: str) -> StepHold:
        """Return the hold of ``step``; raises ``ValueError`` if unknown."""
        name = _step_name(step)
        if name not in self._holds:
            raise ValueError(f"step {name!r} has no reservation")
        return self._holds[name]

    def _sum(self, state: str, field: str) -> Decimal:
        total = _ZERO
        for hold in self._holds.values():
            if hold.state == state:
                value = hold.amount if field == "amount" else hold.actual
                total += value or _ZERO
        return total

    def _balances(self) -> tuple[Decimal, Decimal, Decimal]:
        reserved = self._sum(RESERVED, "amount")
        settled = self._sum(SETTLED, "actual")
        released = _ZERO
        for hold in self._holds.values():
            if hold.state == SETTLED:
                released += hold.amount - (hold.actual or _ZERO)
            elif hold.state == RELEASED:
                released += hold.amount
        return reserved, settled, released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        reserved, settled, released = self._balances()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=released,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step: str, amount: object) -> StepHold:
        """Place a hold of ``amount`` for ``step``.

        Raises ``ValueError`` for a negative or malformed amount, a duplicate
        step, or an amount that would push reserved plus settled past the cap.
        """
        name = _step_name(step)
        value = _money(amount, "amount")
        if name in self._holds:
            raise ValueError(f"step {name!r} is already reserved")
        snap = self.snapshot()
        if value > snap.available:
            raise ValueError(
                f"reserving {value} for {name!r} exceeds the available budget "
                f"{snap.available}"
            )
        hold = StepHold(step=name, amount=value, state=RESERVED)
        self._holds[name] = hold
        self._append("reserve", name, value, None, _ZERO)
        return hold

    def settle(self, step: str, actual: object) -> StepHold:
        """Charge ``actual`` against the hold of ``step`` and refund the rest.

        Raises ``ValueError`` if the step has no hold, is not in the reserved
        state, or the actual cost exceeds the reservation.
        """
        name = _step_name(step)
        hold = self._reserved_hold(name, "settle")
        charge = _money(actual, "actual")
        if charge > hold.amount:
            raise ValueError(
                f"actual {charge} for {name!r} exceeds its reservation {hold.amount}"
            )
        refund = hold.amount - charge
        self._holds[name] = StepHold(
            step=name, amount=hold.amount, state=SETTLED, actual=charge
        )
        self._append("settle", name, hold.amount, charge, refund)
        return self._holds[name]

    def release(self, step: str) -> StepHold:
        """Cancel the hold of ``step`` without charge, returning it to budget."""
        name = _step_name(step)
        hold = self._reserved_hold(name, "release")
        self._holds[name] = StepHold(step=name, amount=hold.amount, state=RELEASED)
        self._append("release", name, hold.amount, None, hold.amount)
        return self._holds[name]

    def reconcile(self) -> list[str]:
        """Replay the audit log and compare with the live balances.

        Returns a list of discrepancy messages; an empty list means the
        ledger balances.
        """
        reserved = settled = released = _ZERO
        for entry in self._log:
            if entry.action == "reserve":
                reserved += entry.amount
            elif entry.action == "settle":
                reserved -= entry.amount
                settled += entry.actual or _ZERO
                released += entry.released
            elif entry.action == "release":
                reserved -= entry.amount
                released += entry.released
        live_reserved, live_settled, live_released = self._balances()
        issues = []
        for label, expected, actual in (
            ("reserved", reserved, live_reserved),
            ("settled", settled, live_settled),
            ("released", released, live_released),
        ):
            if expected != actual:
                issues.append(f"{label}: log replay {expected} != ledger {actual}")
        snap = self.snapshot()
        if snap.cap != snap.reserved + snap.settled + snap.available:
            issues.append("cap does not equal reserved + settled + available")
        return issues

    def _reserved_hold(self, name: str, action: str) -> StepHold:
        if name not in self._holds:
            raise ValueError(f"cannot {action} unreserved step {name!r}")
        hold = self._holds[name]
        if hold.state != RESERVED:
            raise ValueError(f"cannot {action} step {name!r}: it is {hold.state}")
        return hold

    def _append(
        self,
        action: str,
        step: str,
        amount: Decimal,
        actual: Decimal | None,
        released: Decimal,
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step=step,
                amount=amount,
                actual=actual,
                released=released,
            )
        )
