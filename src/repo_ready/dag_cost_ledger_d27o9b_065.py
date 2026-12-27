"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  A :class:`CostLedger` tracks one workflow budget cap
in USD.  Each step first places a *reservation hold* for its estimated cost
with :meth:`CostLedger.reserve`; the hold is later either *settled* with the
actual charge (:meth:`CostLedger.settle`, which releases any unused remainder
as a refund) or *released* in full (:meth:`CostLedger.release`).

All money is a :class:`decimal.Decimal` rounded half-up to whole cents.
``float`` values are refused because they cannot represent cents exactly.

Balances, for a ledger with cap ``C``, open holds ``H`` and settled charges
``S``::

    reserved  = sum of open holds
    settled   = sum of settled charges
    available = C - reserved - settled

The invariant ``reserved + settled <= C`` is enforced on every reservation.
Every accepted operation appends one :class:`AuditEntry` with a sequence
number, so the audit log is ordered and deterministic.

Errors are all subclasses of :class:`LedgerError`, itself a
:class:`ValueError`:

- :class:`OverBudgetError`: a reservation or settlement would exceed the cap
  (or, for settlement, the step's held amount);
- :class:`DuplicateStepError`: the step already holds or settled a reservation;
- :class:`UnreservedStepError`: the step has never been reserved;
- :class:`InvalidTransitionError`: the step is not in a state that allows
  the requested operation (e.g. settling twice, or releasing a settled step).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
    "to_cents",
]

CENT = Decimal("0.01")

_OPEN = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the available budget."""


class DuplicateStepError(LedgerError):
    """The step already has a reservation in this ledger."""


class UnreservedStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the requested operation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, all rounded to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in field order."""
        return {
            "cap": format(self.cap, "f"),
            "reserved": format(self.reserved, "f"),
            "settled": format(self.settled, "f"),
            "available": format(self.available, "f"),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation; ``seq`` starts at 1 and increases by 1.

    ``action`` is one of ``reserve``, ``settle``, ``refund`` or ``release``.
    ``amount`` is the amount the action moved: the hold for ``reserve``, the
    actual charge for ``settle``, the unused remainder for ``refund`` and the
    freed hold for ``release``.
    """

    seq: int
    action: str
    step_id: str
    amount: Decimal


@dataclass
class _Step:
    held: Decimal
    status: str = _OPEN
    charged: Decimal = Decimal("0.00")


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a Decimal rounded half-up to cents.

    Accepts :class:`Decimal`, ``int`` (not ``bool``) and ``str``.  Raises
    :class:`ValueError` for any other type, for text that is not a number,
    and for NaN or infinite values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError(f"{field} must be a Decimal, int or str, got {value!r}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
        if not amount.is_finite():
            raise ValueError(f"{field} must be finite, got {value!r}")
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not a valid amount: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


def _non_negative(value: object, field: str) -> Decimal:
    amount = to_cents(value, field)
    raw = value if isinstance(value, Decimal) else Decimal(value)
    if amount < 0 or raw < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return amount


class CostLedger:
    """Workflow budget ledger with per-step holds, settlements and audit log."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _non_negative(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    # ----- balances -------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return sum(
            (s.held for s in self._steps.values() if s.status == _OPEN),
            Decimal("0.00"),
        )

    @property
    def settled(self) -> Decimal:
        return sum((s.charged for s in self._steps.values()), Decimal("0.00"))

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    @property
    def released(self) -> Decimal:
        """Total cents handed back: released holds plus settlement refunds."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap=self.cap,
            reserved=self.reserved,
            settled=self.settled,
            available=self.available,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return every accepted operation in the order it happened."""
        return tuple(self._log)

    # ----- transitions ----------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for a new step and return the snapshot.

        Raises :class:`DuplicateStepError` if the step was already reserved,
        :class:`OverBudgetError` if the hold exceeds the available budget,
        and :class:`ValueError` for a bad step id or a negative or malformed
        amount.
        """
        sid = _step_id(step_id)
        held = _non_negative(amount, "amount")
        if sid in self._steps:
            raise DuplicateStepError(f"step {sid!r} is already reserved")
        if held > self.available:
            raise OverBudgetError(
                f"reserving {held} for {sid!r} exceeds available {self.available}"
            )
        self._steps[sid] = _Step(held=held)
        self._record("reserve", sid, held)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Settle an open hold with the ``actual`` charge and refund the rest.

        The unused part of the hold (``held - actual``) is returned to the
        budget and logged as a ``refund`` entry when it is non-zero.  Raises
        :class:`UnreservedStepError` for a step never reserved,
        :class:`InvalidTransitionError` for a step that is not open, and
        :class:`OverBudgetError` when ``actual`` exceeds the hold.
        """
        sid = _step_id(step_id)
        step = self._open_step(sid, "settle")
        charge = _non_negative(actual, "actual")
        if charge > step.held:
            raise OverBudgetError(
                f"charge {charge} for {sid!r} exceeds its hold {step.held}"
            )
        refund = step.held - charge
        step.status = _SETTLED
        step.charged = charge
        self._record("settle", sid, charge)
        if refund:
            self._released += refund
            self._record("refund", sid, refund)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel an open hold in full and return the snapshot.

        Raises :class:`UnreservedStepError` for a step never reserved and
        :class:`InvalidTransitionError` for a step that is not open.
        """
        sid = _step_id(step_id)
        step = self._open_step(sid, "release")
        step.status = _RELEASED
        self._released += step.held
        self._record("release", sid, step.held)
        return self.snapshot()

    # ----- helpers --------------------------------------------------------

    def _open_step(self, sid: str, action: str) -> _Step:
        step = self._steps.get(sid)
        if step is None:
            raise UnreservedStepError(f"cannot {action} unreserved step {sid!r}")
        if step.status != _OPEN:
            raise InvalidTransitionError(
                f"cannot {action} step {sid!r}: it is already {step.status}"
            )
        return step

    def _record(self, action: str, sid: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(seq=len(self._log) + 1, action=action, step_id=sid, amount=amount)
        )
