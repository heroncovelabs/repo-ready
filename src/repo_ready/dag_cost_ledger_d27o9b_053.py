"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step first *reserves* a hold against that
cap, then is either *settled* with its actual charge or *released* without a
charge.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``. Floats are rejected.
* ``reserved`` is the sum of open holds; ``settled`` is the sum of settled
  actual charges; ``available = cap - reserved - settled``. ``available`` never
  goes negative.
* A reservation is refused if its hold exceeds ``available``.
* Settling with an actual charge ``a`` against a hold ``h``:
  - ``a <= h``: the remainder ``h - a`` is released back to the budget.
  - ``a > h``: the excess ``a - h`` is accepted only if the free budget
    (``available`` before the settlement) covers it; otherwise the settlement
    is refused and the ledger is unchanged. Accepted excess is counted in
    ``excess``.
* Reconciliation identity, checked by :meth:`CostLedger.reconcile`::

      holds + excess = settled + released + on_hold

  where ``holds`` is the sum of every hold ever reserved, ``excess`` the sum of
  accepted overages, ``settled`` the sum of actual charges, ``released`` the
  sum of refunded remainders, and ``on_hold`` the sum of open holds.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "MAX_AMOUNT",
    "ReconciliationReport",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
# Bound so every intermediate sum stays exact under the default 28-digit context.
MAX_AMOUNT = Decimal("1000000000000.00")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, duplicate steps, unknown steps, invalid
    transitions, and over-budget operations. The ledger is left unchanged."""


def _to_cents(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    quantized = dec.quantize(CENT, rounding=ROUND_HALF_UP)
    if abs(quantized) > MAX_AMOUNT:
        raise LedgerError(f"{name} exceeds the supported maximum {MAX_AMOUNT}")
    return quantized


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at a point in time. All fields are cent-quantized."""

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
    """One ledger event. ``amount`` is the hold (reserve), the actual charge
    (settle), or the released hold (release)."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    excess: Decimal

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "excess": str(self.excess),
        }


@dataclass(frozen=True)
class ReconciliationReport:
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
    state: str = _OPEN
    actual: Decimal = ZERO
    released: Decimal = ZERO
    excess: Decimal = ZERO


@dataclass
class CostLedger:
    """Workflow cost ledger with per-step reservation holds."""

    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(init=False, default_factory=dict)
    _audit: list[AuditEntry] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        cap = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")
        if cap < ZERO:
            raise LedgerError("workflow_cap_usd must not be negative")
        self._cap = cap

    # -- derived totals -------------------------------------------------
    def _sum(self, attr: str, state: str | None = None) -> Decimal:
        total = ZERO
        for step in self._steps.values():
            if state is None or step.state == state:
                total += getattr(step, attr)
        return total

    def _reserved(self) -> Decimal:
        return self._sum("hold", _OPEN)

    def _settled(self) -> Decimal:
        return self._sum("actual", _SETTLED)

    def _available(self) -> Decimal:
        return self._cap - self._reserved() - self._settled()

    # -- public API -----------------------------------------------------
    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved(),
            settled=self._settled(),
            available=self._available(),
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return None if step is None else step.state

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold for ``step_id``. Refused if it exceeds the free budget."""
        step_id = _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if hold < ZERO:
            raise LedgerError("reservation amount must not be negative")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise LedgerError(
                f"reservation {hold} for {step_id!r} exceeds available budget {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._record("reserve", step_id, hold, ZERO, ZERO)
        return self.snapshot()

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge the actual cost of a reserved step and refund any remainder."""
        step_id = _check_step_id(step_id)
        charge = _to_cents(actual, "actual")
        if charge < ZERO:
            raise LedgerError("actual charge must not be negative")
        step = self._open_step(step_id, "settle")
        if charge <= step.hold:
            released = step.hold - charge
            excess = ZERO
        else:
            released = ZERO
            excess = charge - step.hold
            # The overage must come from budget that is free now (not from
            # this step's own hold, which is consumed by the charge).
            free = self._available()
            if excess > free:
                raise LedgerError(
                    f"charge {charge} for {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, but only {free} is free"
                )
        step.state = _SETTLED
        step.actual = charge
        step.released = released
        step.excess = excess
        self._record("settle", step_id, charge, released, excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Drop an open hold with no charge; the whole hold is refunded."""
        step_id = _check_step_id(step_id)
        step = self._open_step(step_id, "release")
        step.state = _RELEASED
        step.released = step.hold
        self._record("release", step_id, step.hold, step.hold, ZERO)
        return self.snapshot()

    def reconcile(self) -> ReconciliationReport:
        """Check holds + excess = settled + released + on_hold."""
        holds = ZERO
        excess = ZERO
        released = ZERO
        on_hold = ZERO
        for step in self._steps.values():
            holds += step.hold
            excess += step.excess
            released += step.released
            if step.state == _OPEN:
                on_hold += step.hold
        return ReconciliationReport(
            holds=holds,
            excess=excess,
            settled=self._settled(),
            released=released,
            on_hold=on_hold,
        )

    # -- internals ------------------------------------------------------
    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _OPEN:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal, excess: Decimal
    ) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                excess=excess,
            )
        )
