"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD. Each step first reserves a hold, then is
settled with its actual charge (or released without a charge). The ledger
keeps every amount as :class:`decimal.Decimal`, quantized to whole cents with
half-up rounding. Floats are rejected.

Rules
-----
* ``reserve(step, amount)`` opens a hold. It is refused when the hold would
  push ``reserved + settled`` past the cap. Each step id may be reserved once.
* ``settle(step, charge)`` closes the hold.
  - ``charge <= hold``: the charge is settled and the remainder is released.
  - ``charge > hold``: the excess is accepted only if the free budget (cap minus
    other open holds minus settled) covers it. The excess is recorded in the
    ledger and counted in reconciliation.
* ``release(step)`` closes a hold with no charge.
* Only a step in the reserved state can be settled or released.

Reconciliation invariant (checked by :meth:`DagCostLedger.reconcile`)::

    holds + excess == settled + released + on_hold

where ``holds`` is the sum of all holds ever opened, ``excess`` is the sum of
all charges above their hold, ``settled`` the sum of all charges, ``released``
the sum of all released remainders, and ``on_hold`` the open holds.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "LedgerError",
    "ReconciliationReport",
]

CENT = Decimal("0.01")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation violates the ledger rules."""


def _to_cents(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _require_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time. All values are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event with the balances after it was applied."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    excess: Decimal
    released: Decimal
    reserved_after: Decimal
    settled_after: Decimal

    def as_dict(self) -> dict[str, str | int]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "excess": str(self.excess),
            "released": str(self.released),
            "reserved_after": str(self.reserved_after),
            "settled_after": str(self.settled_after),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Totals that must satisfy holds + excess == settled + released + on_hold."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    on_hold: Decimal

    @property
    def balanced(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.on_hold


@dataclass
class _Step:
    hold: Decimal
    state: str = _RESERVED
    charge: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


@dataclass
class DagCostLedger:
    """Budget ledger for one workflow. See the module docstring for the rules."""

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)
    _holds: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _excess: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _settled: Decimal = field(default=Decimal("0.00"), init=False, repr=False)
    _released: Decimal = field(default=Decimal("0.00"), init=False, repr=False)

    def __post_init__(self) -> None:
        cap = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")
        if cap < 0:
            raise LedgerError("workflow_cap_usd must not be negative")
        self._cap = cap

    # -- derived balances -------------------------------------------------

    def _reserved(self) -> Decimal:
        total = Decimal("0.00")
        for step in self._steps.values():
            if step.state == _RESERVED:
                total += step.hold
        return total

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._reserved()
        settled = self._settled
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _record(self, action: str, step_id: str, amount: Decimal,
                excess: Decimal = Decimal("0.00"),
                released: Decimal = Decimal("0.00")) -> None:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                excess=excess,
                released=released,
                reserved_after=snap.reserved,
                settled_after=snap.settled,
            )
        )

    # -- transitions ------------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Open a hold for ``step_id``. Returns the cent-quantized hold."""
        step_id = _require_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if hold < 0:
            raise LedgerError("reservation amount must not be negative")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} is already reserved")
        snap = self.snapshot()
        if hold > snap.available:
            raise LedgerError(
                f"reservation {hold} for step {step_id!r} exceeds available budget {snap.available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds += hold
        self._record("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, charge: object) -> Decimal:
        """Close the hold of ``step_id`` with its actual ``charge``.

        Returns the cent-quantized charge. A charge above the hold is accepted
        only if the free budget covers the excess.
        """
        step_id = _require_step_id(step_id)
        charge_amt = _to_cents(charge, "charge")
        step = self._require_reserved(step_id, "settle")
        if charge_amt < 0:
            raise LedgerError("charge must not be negative")
        excess = Decimal("0.00")
        released = Decimal("0.00")
        if charge_amt > step.hold:
            excess = charge_amt - step.hold
            # Free budget with this step's hold removed.
            free = self._cap - (self._reserved() - step.hold) - self._settled
            if charge_amt > free:
                raise LedgerError(
                    f"charge {charge_amt} for step {step_id!r} exceeds free budget {free}"
                )
        else:
            released = step.hold - charge_amt
        step.state = _SETTLED
        step.charge = charge_amt
        step.excess = excess
        step.released = released
        self._settled += charge_amt
        self._excess += excess
        self._released += released
        self._record("settle", step_id, charge_amt, excess=excess, released=released)
        return charge_amt

    def release(self, step_id: str) -> Decimal:
        """Close the hold of ``step_id`` without a charge. Returns the released amount."""
        step_id = _require_step_id(step_id)
        step = self._require_reserved(step_id, "release")
        step.state = _RELEASED
        step.released = step.hold
        self._released += step.hold
        self._record("release", step_id, step.hold, released=step.hold)
        return step.hold

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    # -- reconciliation ---------------------------------------------------

    def reconcile(self) -> ReconciliationReport:
        """Return the ledger totals; raise :class:`LedgerError` if they do not balance."""
        report = ReconciliationReport(
            holds=self._holds,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            on_hold=self._reserved(),
        )
        if not report.balanced:
            raise LedgerError(f"ledger does not reconcile: {report}")
        return report
