"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`DagCostLedger` is created with a workflow budget cap.  Each step of
the workflow goes through a small state machine:

- :meth:`DagCostLedger.reserve` places a hold for a step's estimated cost;
- :meth:`DagCostLedger.settle` records the actual charge of a reserved step and
  releases the unused remainder of its hold back to the budget (a partial
  refund);
- :meth:`DagCostLedger.release` cancels a reservation without any charge.

All money is :class:`decimal.Decimal`; floats are rejected because they cannot
represent cents exactly.  Amounts are rounded half-up to whole cents on entry.
Balances are reported by :meth:`DagCostLedger.snapshot` as::

    available = cap - reserved - settled

Every accepted operation appends an :class:`AuditEntry` to the ordered audit
log.  :meth:`DagCostLedger.reconcile` replays that log independently of the
per-step records and fails with :class:`LedgerError` if the two disagree.

Pure standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnknownStepError",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the workflow cap or its hold."""


class DuplicateStepError(LedgerError):
    """A step already holds (or held) a reservation."""


class UnknownStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The operation is not allowed in the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at one moment; all fields are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event.

    ``action`` is ``"reserve"``, ``"settle"``, ``"refund"`` or ``"release"``.
    ``amount`` is the hold, the actual charge, the refunded remainder or the
    released hold, respectively.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal


@dataclass
class _StepRecord:
    hold: Decimal
    state: str = RESERVED
    actual: Decimal = ZERO
    refund: Decimal = ZERO


def _to_cents(value: object, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(
            f"{field_name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        amount = Decimal(value) if not isinstance(value, Decimal) else value
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{field_name} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field_name} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{field_name} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{field_name} is too large: {value!r}") from None


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id.strip()


@dataclass
class DagCostLedger:
    """Budget ledger for one workflow run.

    ``workflow_cap_usd`` is the total the workflow may commit (reserved plus
    settled).  It is a non-negative finite amount, rounded to cents.
    """

    workflow_cap_usd: Decimal
    _steps: dict[str, _StepRecord] = field(default_factory=dict, init=False, repr=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = _to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # -- queries -----------------------------------------------------------

    def _totals(self) -> tuple[Decimal, Decimal]:
        reserved = sum(
            (r.hold for r in self._steps.values() if r.state == RESERVED), ZERO
        )
        settled = sum((r.actual for r in self._steps.values() if r.state == SETTLED), ZERO)
        return Decimal(reserved).quantize(CENT), Decimal(settled).quantize(CENT)

    def snapshot(self) -> BalanceSnapshot:
        """Return the cap, reserved, settled and available balances."""
        reserved, settled = self._totals()
        available = self.workflow_cap_usd - reserved - settled
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=reserved,
            settled=settled,
            available=available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Ordered audit entries, oldest first."""
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        """Return ``reserved``, ``settled``, ``released`` or ``None`` if unknown."""
        record = self._steps.get(_check_step_id(step_id))
        return None if record is None else record.state

    # -- transitions -------------------------------------------------------

    def _append(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Hold ``amount`` for ``step_id``; return the cent-rounded hold.

        Raises :class:`DuplicateStepError` if the step was ever reserved and
        :class:`OverBudgetError` if the hold would push reserved plus settled
        past the cap.
        """
        sid = _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if sid in self._steps:
            raise DuplicateStepError(f"step {sid!r} already has a reservation")
        snap = self.snapshot()
        if hold > snap.available:
            raise OverBudgetError(
                f"reserving {hold} for {sid!r} exceeds available {snap.available}"
            )
        self._steps[sid] = _StepRecord(hold=hold)
        self._append("reserve", sid, hold)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step_id``.

        The unused remainder of the hold is refunded.  Returns the refunded
        remainder.  Raises :class:`UnknownStepError` for an unreserved step,
        :class:`InvalidTransitionError` if the step is not in the reserved
        state, and :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        sid = _check_step_id(step_id)
        record = self._require(sid)
        if record.state != RESERVED:
            raise InvalidTransitionError(f"cannot settle step {sid!r} in state {record.state}")
        charge = _to_cents(actual, "actual")
        if charge > record.hold:
            raise OverBudgetError(
                f"actual {charge} for {sid!r} exceeds its reservation {record.hold}"
            )
        refund = record.hold - charge
        record.state = SETTLED
        record.actual = charge
        record.refund = refund
        self._append("settle", sid, charge)
        if refund > 0:
            self._append("refund", sid, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel the reservation of ``step_id`` and return the released hold."""
        sid = _check_step_id(step_id)
        record = self._require(sid)
        if record.state != RESERVED:
            raise InvalidTransitionError(f"cannot release step {sid!r} in state {record.state}")
        record.state = RELEASED
        self._append("release", sid, record.hold)
        return record.hold

    def _require(self, sid: str) -> _StepRecord:
        record = self._steps.get(sid)
        if record is None:
            raise UnknownStepError(f"step {sid!r} has no reservation")
        return record

    # -- reconciliation ----------------------------------------------------

    def reconcile(self) -> BalanceSnapshot:
        """Replay the audit log and check it against the step records.

        Returns the snapshot when both agree; raises :class:`LedgerError`
        otherwise.
        """
        reserved_log = ZERO
        settled_log = ZERO
        for entry in self._log:
            if entry.action == "reserve":
                reserved_log += entry.amount
            elif entry.action == "settle":
                reserved_log -= entry.amount
                settled_log += entry.amount
            elif entry.action == "refund":
                reserved_log -= entry.amount
            elif entry.action == "release":
                reserved_log -= entry.amount
            else:
                raise LedgerError(f"unknown audit action {entry.action!r}")
        reserved, settled = self._totals()
        if reserved_log != reserved or settled_log != settled:
            raise LedgerError(
                f"ledger mismatch: log reserved={reserved_log} settled={settled_log}, "
                f"records reserved={reserved} settled={settled}"
            )
        return self.snapshot()
