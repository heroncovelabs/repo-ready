"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step reserves (holds) an estimate before it
runs, then settles with its actual charge. Settling below the hold releases
the remainder back to the free budget.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``. Floats are rejected; ``int`` and ``str`` are converted
  exactly.
* ``reserved + settled <= cap`` is an invariant. A hold that would exceed the
  free budget (``cap - reserved - settled``) is refused.
* A charge above its hold is **accepted only if the free budget covers the
  excess** (``charge - hold``). The excess is counted in ``settled``. Otherwise
  the charge is refused and the step stays reserved.
* A charge at or below its hold settles the charge and releases
  ``hold - charge`` (a partial refund).
* ``release`` cancels an open hold in full without a charge.

Reconciliation identity, checked by :meth:`CostLedger.reconcile`::

    holds_total + excess_total == settled_total + released_total + open_holds

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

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

AmountLike = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised when an operation would break a ledger rule."""


def to_cents(value: AmountLike, *, name: str = "amount") -> Decimal:
    """Convert ``value`` to a Decimal rounded half-up to cents.

    Floats, booleans, non-finite values and unparseable strings are rejected.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


def _non_negative(value: AmountLike, name: str) -> Decimal:
    dec = to_cents(value, name=name)
    if dec < 0:
        raise LedgerError(f"{name} must not be negative")
    return dec


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance state at one point in the ledger's history."""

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
    """One ordered ledger event. ``seq`` starts at 1 and increases by 1."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    excess: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation:
    """Totals used to check the ledger identity."""

    holds_total: Decimal
    excess_total: Decimal
    settled_total: Decimal
    released_total: Decimal
    open_holds: Decimal
    difference: Decimal

    @property
    def balanced(self) -> bool:
        return self.difference == ZERO


@dataclass
class _Step:
    hold: Decimal
    state: str = "reserved"  # "reserved" | "settled" | "released"
    charge: Decimal = ZERO


class CostLedger:
    """Workflow budget ledger. Use :meth:`reserve`, :meth:`settle`, :meth:`release`."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self.cap: Decimal = _non_negative(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._log: list[AuditEntry] = []
        self._holds_total: Decimal = ZERO
        self._excess_total: Decimal = ZERO
        self._settled: Decimal = ZERO
        self._released: Decimal = ZERO
        self._reserved: Decimal = ZERO

    # -- helpers -----------------------------------------------------------

    def _free(self) -> Decimal:
        return self.cap - self._reserved - self._settled

    def _check_step_id(self, step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _get(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal,
                excess: Decimal = ZERO, released: Decimal = ZERO) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            excess=excess,
            released=released,
            snapshot=self.snapshot(),
        )
        self._log.append(entry)
        return entry

    # -- operations --------------------------------------------------------

    def reserve(self, step_id: str, hold_usd: AmountLike) -> AuditEntry:
        """Place a hold for a new step. Refused if it exceeds the free budget."""
        self._check_step_id(step_id)
        hold = _non_negative(hold_usd, "hold_usd")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._free():
            raise LedgerError(
                f"hold {hold} for step {step_id!r} exceeds free budget {self._free()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._holds_total += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, charge_usd: AmountLike) -> AuditEntry:
        """Settle an open step with its actual charge.

        Charge <= hold: the remainder is released.
        Charge > hold: accepted only if the free budget covers the excess.
        """
        charge = _non_negative(charge_usd, "charge_usd")
        step = self._get(step_id)
        if step.state != "reserved":
            raise LedgerError(f"step {step_id!r} is already {step.state}")
        if charge <= step.hold:
            excess = ZERO
            released = step.hold - charge
        else:
            excess = charge - step.hold
            released = ZERO
            # Free budget with this hold still counted as reserved.
            if excess > self._free():
                raise LedgerError(
                    f"charge {charge} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, more than free budget {self._free()}"
                )
        self._reserved -= step.hold
        self._settled += charge
        self._excess_total += excess
        self._released += released
        step.state = "settled"
        step.charge = charge
        return self._record("settle", step_id, charge, excess=excess, released=released)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel an open step's hold in full, without a charge."""
        step = self._get(step_id)
        if step.state != "reserved":
            raise LedgerError(f"step {step_id!r} is already {step.state}")
        self._reserved -= step.hold
        self._released += step.hold
        step.state = "released"
        return self._record("release", step_id, step.hold, released=step.hold)

    # -- reporting ---------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._free(),
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str:
        return self._get(step_id).state

    def reconcile(self) -> Reconciliation:
        """Check ``holds + excess == settled + released + open holds``."""
        open_holds = self._reserved
        left = self._holds_total + self._excess_total
        right = self._settled + self._released + open_holds
        return Reconciliation(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled_total=self._settled,
            released_total=self._released,
            open_holds=open_holds,
            difference=left - right,
        )
