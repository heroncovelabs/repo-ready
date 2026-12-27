"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`CostLedger` tracks a workflow budget cap and,
per step:

- ``reserve(step, amount)`` places a hold for the step's estimated cost;
- ``settle(step, actual)`` charges the actual cost against the hold and
  releases the unused remainder (a partial refund) back to the budget;
- ``release(step)`` drops an unsettled hold without charging anything.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Amounts must be non-negative; floats are rejected so no
binary rounding error can leak in.  A reservation is refused when it would
push reserved plus settled spend past ``workflow_cap_usd``.

:meth:`CostLedger.snapshot` returns deterministic balances (cap, reserved,
settled, available) and :attr:`CostLedger.audit_log` records every accepted
transition in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "to_cents",
]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, unknown steps or refused transitions."""


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded to whole cents.

    ``int``, ``str`` and :class:`Decimal` are accepted; ``float`` and
    ``bool`` are rejected.  Raises :class:`LedgerError` for anything
    malformed, non-finite or negative.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except (InvalidOperation, ValueError):
            raise LedgerError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget balances; all values are Decimal cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger transition, in the order it happened."""

    sequence: int
    action: str
    step: str
    amount: Decimal
    released: Decimal


class CostLedger:
    """Budget ledger for one workflow with per-step holds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        if cap <= 0:
            raise LedgerError("workflow_cap_usd must be greater than zero")
        self._cap = cap
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    @staticmethod
    def _step_name(step: object) -> str:
        if not isinstance(step, str) or not step.strip():
            raise LedgerError(f"step must be a non-empty string, got {step!r}")
        return step.strip()

    def _record(self, action: str, step: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step=step,
                amount=amount,
                released=released,
            )
        )

    def _committed(self) -> Decimal:
        return self._reserved + self._settled

    def reserve(self, step: object, amount: object) -> BalanceSnapshot:
        """Hold ``amount`` for ``step``; refuse duplicates and over-budget holds."""
        name = self._step_name(step)
        value = to_cents(amount, "amount")
        if name in self._holds or name in self._settled_steps:
            raise LedgerError(f"step already reserved: {name!r}")
        if self._committed() + value > self._cap:
            raise LedgerError(
                f"reservation for {name!r} exceeds workflow cap "
                f"{self._cap} (committed {self._committed()}, requested {value})"
            )
        self._holds[name] = value
        self._reserved += value
        self._record("reserve", name, value, Decimal("0.00"))
        return self.snapshot()

    def settle(self, step: object, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the hold of ``step`` and refund the rest.

        Refused when the step has no open hold or when ``actual`` exceeds the
        reserved amount.
        """
        name = self._step_name(step)
        if name in self._settled_steps:
            raise LedgerError(f"step already settled: {name!r}")
        if name not in self._holds:
            raise LedgerError(f"cannot settle unreserved step: {name!r}")
        charge = to_cents(actual, "actual")
        held = self._holds[name]
        if charge > held:
            raise LedgerError(
                f"actual {charge} exceeds reservation {held} for {name!r}"
            )
        released = held - charge
        del self._holds[name]
        self._reserved -= held
        self._settled += charge
        self._settled_steps[name] = charge
        self._record("settle", name, charge, released)
        return self.snapshot()

    def release(self, step: object) -> BalanceSnapshot:
        """Drop the open hold of ``step`` without charging it."""
        name = self._step_name(step)
        if name not in self._holds:
            raise LedgerError(f"cannot release unreserved step: {name!r}")
        held = self._holds.pop(name)
        self._reserved -= held
        self._record("release", name, Decimal("0.00"), held)
        return self.snapshot()

    def snapshot(self) -> BalanceSnapshot:
        """Return current balances; ``available`` is cap minus reserved minus settled."""
        zero = Decimal("0.00")
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved.quantize(CENT) if self._reserved else zero,
            settled=self._settled.quantize(CENT) if self._settled else zero,
            available=(self._cap - self._committed()).quantize(CENT),
        )
