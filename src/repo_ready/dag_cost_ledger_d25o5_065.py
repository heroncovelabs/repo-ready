"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`WorkflowCostLedger` tracks a workflow budget
cap (``workflow_cap_usd``) and, per step:

- a reservation hold, taken before the step runs (:meth:`reserve`);
- an actual settled charge, recorded when the step finishes (:meth:`settle`).

Settling a hold for less than was reserved refunds the difference: the
unused remainder is released back to the available budget.

All money is :class:`~decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are rejected because they cannot represent cents
exactly.

Balances, for a cap ``C``, open holds ``R`` and settled charges ``S``:

- ``reserved``: sum of open holds;
- ``settled``: sum of actual charges;
- ``available``: ``C - reserved - settled``, never negative.

:meth:`WorkflowCostLedger.snapshot` returns these as a
:class:`BalanceSnapshot`; :meth:`WorkflowCostLedger.audit_log` returns the
ordered :class:`AuditEntry` tuples of every accepted operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0")


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded to whole cents.

    Accepts ``Decimal``, ``int`` and ``str`` (a decimal literal).  Rounds
    half-up to two places.  Raises :class:`ValueError` for floats, booleans,
    malformed or non-finite text, and negative values.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a decimal amount: {value!r}") from None
    else:
        raise ValueError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if not number.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if number < _ZERO:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return number.quantize(CENT, rounding=ROUND_HALF_UP)


def _require_step(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise ValueError(f"step must be a non-empty string, got {step!r}")
    return step.strip()


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a ledger at one point; all values are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation, numbered from 1 in the order applied.

    ``action`` is ``"reserve"`` or ``"settle"``; ``amount`` is the hold
    amount for reserve and the actual charge for settle; ``released`` is the
    refunded remainder for settle (zero for reserve).
    """

    sequence: int
    action: str
    step: str
    amount: Decimal
    released: Decimal
    available_after: Decimal


class WorkflowCostLedger:
    """Budget ledger for one workflow with a fixed cap in USD."""

    def __init__(self, workflow_cap_usd: object) -> None:
        cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        if cap <= _ZERO:
            raise ValueError(f"workflow_cap_usd must be positive, got {workflow_cap_usd!r}")
        self._cap = cap
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._reserved_total = _ZERO
        self._settled_total = _ZERO
        self._log: list[AuditEntry] = []

    def _available(self) -> Decimal:
        return self._cap - self._reserved_total - self._settled_total

    def _record(self, action: str, step: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step=step,
                amount=amount,
                released=released,
                available_after=self._available(),
            )
        )

    def reserve(self, step: str, amount: object) -> Decimal:
        """Hold ``amount`` for ``step``; return the available budget afterwards.

        Raises :class:`ValueError` for an empty step name, a malformed or
        negative amount, a step that already has a hold or a settled charge,
        or an amount that would take committed spend past the cap.
        """
        name = _require_step(step)
        hold = to_cents(amount, "amount")
        if name in self._holds or name in self._settled:
            raise ValueError(f"step {name!r} already has a reservation")
        if hold > self._available():
            raise ValueError(
                f"reserving {hold} for {name!r} exceeds available budget {self._available()}"
            )
        self._holds[name] = hold
        self._reserved_total += hold
        self._record("reserve", name, hold, _ZERO)
        return self._available()


    def settle(self, step: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step``.

        The unused part of the hold is released back to the budget.  Returns
        the released remainder.  Raises :class:`ValueError` when the step has
        no open reservation (never reserved, or already settled) or when
        ``actual`` is malformed, negative or larger than the hold.
        """
        name = _require_step(step)
        charge = to_cents(actual, "actual")
        if name not in self._holds:
            raise ValueError(f"step {name!r} has no open reservation to settle")
        hold = self._holds[name]
        if charge > hold:
            raise ValueError(f"actual {charge} for {name!r} exceeds its hold {hold}")
        released = hold - charge
        del self._holds[name]
        self._reserved_total -= hold
        self._settled[name] = charge
        self._settled_total += charge
        self._record("settle", name, charge, released)
        return released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved_total,
            settled=self._settled_total,
            available=self._available(),
        )

    def reconcile(self) -> BalanceSnapshot:
        """Check the balance invariants and return the snapshot.

        Verifies that the running totals equal the sums of the per-step
        holds and charges, that nothing is negative, and that
        ``cap == reserved + settled + available``.  Raises
        :class:`RuntimeError` if any check fails.
        """
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._settled.values(), _ZERO)
        if reserved != self._reserved_total or settled != self._settled_total:
            raise RuntimeError("ledger totals do not match per-step entries")
        snap = self.snapshot()
        if snap.available < _ZERO:
            raise RuntimeError("ledger is over budget")
        if snap.cap != snap.reserved + snap.settled + snap.available:
            raise RuntimeError("ledger balances do not add up to the cap")
        return snap

    def open_holds(self) -> dict[str, Decimal]:
        """Return a copy of the open holds keyed by step, in sorted step order."""
        return {step: self._holds[step] for step in sorted(self._holds)}

    def settled_charges(self) -> dict[str, Decimal]:
        """Return a copy of the settled charges keyed by step, in sorted step order."""
        return {step: self._settled[step] for step in sorted(self._settled)}

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return every accepted operation, in the order it was applied."""
        return tuple(self._log)
