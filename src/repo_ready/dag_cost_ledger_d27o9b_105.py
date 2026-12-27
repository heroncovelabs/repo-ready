"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowLedger` owns a workflow budget cap.  Each step reserves a
hold before it runs, then either settles (charges its actual cost) or is
released (the whole hold goes back to the budget).

Rules
-----
* All money is :class:`decimal.Decimal`.  ``float`` inputs are rejected.
  Values are checked for sign and finiteness *before* rounding, then rounded
  half-up to cents.  ``-0.004`` is therefore rejected rather than becoming
  ``-0.00``.
* ``reserved``  = sum of open holds.
  ``settled``   = sum of actual charges.
  ``available`` = ``cap - reserved - settled``.
* A hold must fit in ``available``.
* Settling a step with charge ``C`` against hold ``H``:

  - ``C <= H``: ``C`` is settled and ``H - C`` is released.
  - ``C > H``: the excess ``C - H`` must fit in ``available``; it is refused
    otherwise.  The excess is recorded so reconciliation still balances.

* Reconciliation identity (always checked)::

      holds + excess == settled + released + on_hold

  where ``holds`` is the sum of every hold ever reserved.

* A step id can be reserved only once.  Settle and release apply only to open
  steps.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "AuditEntry",
    "BudgetExceededError",
    "LedgerError",
    "Snapshot",
    "WorkflowLedger",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0")

_OPEN = "open"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, duplicate steps, or invalid transitions."""


class BudgetExceededError(LedgerError):
    """Raised when a hold or an overage would exceed the workflow cap."""


@dataclass(frozen=True)
class Snapshot:
    """Balance snapshot with every amount rounded to cents."""

    cap_usd: str
    reserved_usd: str
    settled_usd: str
    available_usd: str

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap_usd": self.cap_usd,
            "reserved_usd": self.reserved_usd,
            "settled_usd": self.settled_usd,
            "available_usd": self.available_usd,
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, numbered in order from 1."""

    seq: int
    action: str
    step_id: str
    amount_usd: str
    released_usd: str
    excess_usd: str
    available_usd: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount_usd": self.amount_usd,
            "released_usd": self.released_usd,
            "excess_usd": self.excess_usd,
            "available_usd": self.available_usd,
        }


@dataclass
class _Step:
    hold: Decimal
    state: str
    charged: Decimal = _ZERO


def _to_decimal(value: Any, name: str) -> Decimal:
    """Return a finite Decimal from ``value``, checking sign before rounding."""
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise LedgerError(f"{name} is not a decimal number: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be a Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    return dec


def _money(value: Any, name: str) -> Decimal:
    """Validate a non-negative amount and round it half-up to cents.

    The sign is checked on the raw value, so a tiny negative such as
    ``-0.004`` is refused instead of rounding to ``-0.00``.
    """
    dec = _to_decimal(value, name)
    if dec < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return dec.quantize(_CENT, rounding=ROUND_HALF_UP)


def _fmt(value: Decimal) -> str:
    return str(value.quantize(_CENT, rounding=ROUND_HALF_UP))


class WorkflowLedger:
    """Budget ledger for one workflow.

    Every successful mutation appends one :class:`AuditEntry`.  Rejected
    operations raise :class:`LedgerError` and leave the ledger unchanged.
    """

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._steps: Dict[str, _Step] = {}
        self._order: List[str] = []
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._excess = _ZERO
        self._holds_total = _ZERO
        self._audit: List[AuditEntry] = []

    # ----------------------------------------------------------- properties
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return self._reserved

    @property
    def settled(self) -> Decimal:
        return self._settled

    @property
    def released(self) -> Decimal:
        return self._released

    @property
    def excess(self) -> Decimal:
        return self._excess

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._audit)

    # ----------------------------------------------------------- operations
    def reserve(self, step_id: str, hold_usd: Any) -> None:
        """Hold ``hold_usd`` for ``step_id`` before the step runs."""
        sid = self._step_name(step_id)
        if sid in self._steps:
            raise LedgerError(f"step {sid!r} already has a reservation")
        hold = _money(hold_usd, "hold_usd")
        if hold > self.available:
            raise BudgetExceededError(
                f"hold {_fmt(hold)} for step {sid!r} exceeds available {_fmt(self.available)}"
            )
        self._steps[sid] = _Step(hold=hold, state=_OPEN)
        self._order.append(sid)
        self._reserved += hold
        self._holds_total += hold
        self._record("reserve", sid, hold, _ZERO, _ZERO)

    def settle(self, step_id: str, charge_usd: Any) -> None:
        """Charge the actual cost of an open step and release the remainder.

        A charge above the hold is accepted only if the excess fits in the
        available budget.
        """
        sid = self._open_step(step_id, "settle")
        step = self._steps[sid]
        charge = _money(charge_usd, "charge_usd")
        if charge <= step.hold:
            released = step.hold - charge
            excess = _ZERO
        else:
            released = _ZERO
            excess = charge - step.hold
            # After settling, settled' + reserved' = settled + reserved + excess,
            # so the cap holds exactly when excess <= available.
            if excess > self.available:
                raise BudgetExceededError(
                    f"charge {_fmt(charge)} for step {sid!r} exceeds hold "
                    f"{_fmt(step.hold)} by {_fmt(excess)}, "
                    f"which is more than available {_fmt(self.available)}"
                )
        self._reserved -= step.hold
        self._settled += charge
        self._released += released
        self._excess += excess
        step.charged = charge
        step.state = _SETTLED
        self._record("settle", sid, charge, released, excess)

    def release(self, step_id: str) -> None:
        """Cancel an open step and return its whole hold to the budget."""
        sid = self._open_step(step_id, "release")
        step = self._steps[sid]
        self._reserved -= step.hold
        self._released += step.hold
        step.state = _RELEASED
        self._record("release", sid, step.hold, step.hold, _ZERO)

    # ----------------------------------------------------------- reporting
    def snapshot(self) -> Snapshot:
        """Return the balances, each rounded to cents."""
        return Snapshot(
            cap_usd=_fmt(self._cap),
            reserved_usd=_fmt(self._reserved),
            settled_usd=_fmt(self._settled),
            available_usd=_fmt(self.available),
        )

    def step_state(self, step_id: str) -> Optional[str]:
        """Return ``open``, ``settled``, ``released``, or ``None`` if unknown."""
        step = self._steps.get(step_id)
        return None if step is None else step.state

    def reconcile(self) -> Dict[str, str]:
        """Check ``holds + excess == settled + released + on_hold``.

        Returns the four totals and the two sides of the identity.  Raises
        :class:`LedgerError` if they differ.
        """
        lhs = self._holds_total + self._excess
        rhs = self._settled + self._released + self._reserved
        if lhs != rhs:
            raise LedgerError(
                f"reconciliation failed: holds+excess={_fmt(lhs)} "
                f"!= settled+released+on_hold={_fmt(rhs)}"
            )
        return {
            "holds_usd": _fmt(self._holds_total),
            "excess_usd": _fmt(self._excess),
            "settled_usd": _fmt(self._settled),
            "released_usd": _fmt(self._released),
            "on_hold_usd": _fmt(self._reserved),
        }

    # ----------------------------------------------------------- internals
    @staticmethod
    def _step_name(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id.strip()

    def _open_step(self, step_id: Any, action: str) -> str:
        sid = self._step_name(step_id)
        step = self._steps.get(sid)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {sid!r}")
        if step.state != _OPEN:
            raise LedgerError(f"cannot {action} step {sid!r}: it is already {step.state}")
        return sid

    def _record(
        self, action: str, sid: str, amount: Decimal, released: Decimal, excess: Decimal
    ) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=sid,
                amount_usd=_fmt(amount),
                released_usd=_fmt(released),
                excess_usd=_fmt(excess),
                available_usd=_fmt(self.available),
            )
        )
