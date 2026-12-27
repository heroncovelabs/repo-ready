"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step first reserves a hold, then settles
with an actual charge (or releases the hold without charging).

Rules
-----
* Every amount is validated as given (Decimal, int or decimal string; floats
  are rejected) and its sign is checked *before* rounding, so ``-0.004`` is
  refused rather than rounding to ``-0.00``.  Accepted amounts are then
  rounded half-up to whole cents.
* ``settled + open holds <= cap`` always holds.  A reservation that would
  break this is refused.
* Settling a charge at or below its hold refunds the remainder as
  ``released``.  A charge above its hold is accepted only when the free
  budget covers the excess; the excess is then counted separately.
* Reconciliation: ``holds + excess == settled + released + on_hold``.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "Reconciliation",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests and invalid transitions."""


def to_cents(value: object, *, field: str = "amount") -> Decimal:
    """Validate a non-negative amount and round it half-up to cents.

    The sign is checked on the value as given, before rounding.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        raw = value
    elif isinstance(value, int):
        raw = Decimal(value)
    elif isinstance(value, str):
        try:
            raw = Decimal(value.strip())
        except InvalidOperation as exc:
            raise LedgerError(f"{field} is not a decimal number: {value!r}") from exc
    else:
        raise LedgerError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if not raw.is_finite():
        raise LedgerError(f"{field} must be finite")
    if raw < 0:
        raise LedgerError(f"{field} must not be negative: {value!r}")
    quantized = raw.quantize(CENT, rounding=ROUND_HALF_UP)
    if quantized.is_zero():
        return ZERO
    return quantized


@dataclass(frozen=True)
class BalanceSnapshot:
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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal


@dataclass(frozen=True)
class Reconciliation:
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
    state: str = "held"  # "held" | "settled" | "released"
    settled: Decimal = ZERO
    released: Decimal = ZERO
    excess: Decimal = ZERO


class CostLedger:
    """Workflow budget ledger with per-step reservation holds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    # -- internal helpers -------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _open_holds(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.state == "held"), ZERO
        )

    def _settled_total(self) -> Decimal:
        return sum((s.settled for s in self._steps.values()), ZERO)

    def _log(self, action: str, step_id: str, amount: Decimal,
             released: Decimal = ZERO, excess: Decimal = ZERO) -> None:
        self._audit.append(
            AuditEntry(len(self._audit) + 1, action, step_id, amount, released, excess)
        )

    def _held_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != "held":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    # -- public API -------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold for ``step_id``. Returns the rounded hold amount."""
        step_id = self._check_step_id(step_id)
        hold = to_cents(amount, field="hold")
        if step_id in self._steps:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        available = self._cap - self._open_holds() - self._settled_total()
        if hold > available:
            raise LedgerError(
                f"reservation {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._log("reserve", step_id, hold)
        return hold

    def settle(self, step_id: str, charge: object) -> Decimal:
        """Settle ``step_id`` with an actual charge. Returns the charge in cents."""
        step_id = self._check_step_id(step_id)
        charge_c = to_cents(charge, field="charge")
        step = self._held_step(step_id, "settle")
        hold = step.hold
        if charge_c <= hold:
            released = hold - charge_c
            excess = ZERO
        else:
            excess = charge_c - hold
            released = ZERO
            # Free budget left once this hold is replaced by the charge.
            free = self._cap - self._open_holds() - self._settled_total()
            if excess > free:
                raise LedgerError(
                    f"charge {charge_c} for step {step_id!r} exceeds hold {hold} "
                    f"by {excess}, free budget is {free}"
                )
        step.state = "settled"
        step.settled = charge_c
        step.released = released
        step.excess = excess
        self._log("settle", step_id, charge_c, released, excess)
        return charge_c

    def release(self, step_id: str) -> Decimal:
        """Release the whole hold of ``step_id`` without charging it."""
        step_id = self._check_step_id(step_id)
        step = self._held_step(step_id, "release")
        step.state = "released"
        step.released = step.hold
        self._log("release", step_id, step.hold, step.hold)
        return step.hold

    def snapshot(self) -> BalanceSnapshot:
        reserved = self._open_holds()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def reconcile(self) -> Reconciliation:
        holds = sum((s.hold for s in self._steps.values()), ZERO)
        excess = sum((s.excess for s in self._steps.values()), ZERO)
        released = sum((s.released for s in self._steps.values()), ZERO)
        return Reconciliation(
            holds=holds,
            excess=excess,
            settled=self._settled_total(),
            released=released,
            on_hold=self._open_holds(),
        )
