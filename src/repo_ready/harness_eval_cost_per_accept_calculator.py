"""Compute the total cost per accepted outcome of a harness evaluation run.

Inputs
------
Each :class:`AttemptRecord` is one attempt at one task: the task id, whether
the task targets a ``"public repo"`` or a ``"private repo"``, the attempt
number (1 for the first try, 2 for the first retry, ...), the attempt status
(``"accepted"``, ``"rejected"`` or ``"failed"``), the execution cost of the
attempt and the verification cost spent checking it.

Model
-----
Every attempt is paid for, whether or not it is accepted::

    total_cost              = execution_cost + verification_cost
    wasted_cost             = total cost of every non-accepted attempt
    retries                 = attempts - distinct tasks
    cost_per_accepted       = total_cost / accepted outcomes
    accepted_attempt_cost   = total cost of the accepted attempts only
    overhead_multiplier     = total_cost / accepted_attempt_cost

An accepted outcome is a task with an accepted attempt.  A task has at most
one accepted attempt and no attempts after it.  The same breakdown is
reported per repo visibility.

Rates and ratios are ``None`` when their denominator is zero.  All arithmetic
uses :class:`decimal.Decimal`; floats are rejected so results are exact and
deterministic.  Money is rounded half-up to cents, ratios to four decimal
places.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Iterable

__all__ = [
    "ATTEMPT_STATUSES",
    "REPO_VISIBILITIES",
    "AttemptRecord",
    "CostBreakdown",
    "CostPerAcceptReport",
    "calculate_cost_per_accept",
    "render_cost_per_accept_markdown",
]

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
REPO_VISIBILITIES = (PUBLIC_REPO, PRIVATE_REPO)
ATTEMPT_STATUSES = ("accepted", "rejected", "failed")
SIGNATURE = "The Ormas team"

_CENTS = Decimal("0.01")
_RATIO = Decimal("0.0001")


def _to_decimal(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _money(value: Decimal) -> Decimal:
    return value.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _ratio(numerator: Decimal, denominator: Decimal) -> Decimal | None:
    if denominator == 0:
        return None
    return (numerator / denominator).quantize(_RATIO, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class AttemptRecord:
    """One attempt at one task.

    Cost fields accept ``Decimal``, ``int`` or numeric ``str`` values and are
    normalized to ``Decimal``.  Raises ``TypeError`` for wrongly typed fields
    and ``ValueError`` for empty, unknown or negative values.
    """

    task_id: str
    repo_visibility: str
    attempt_number: int
    status: str
    execution_cost: Decimal
    verification_cost: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        for name in ("task_id", "repo_visibility", "status"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a str, got {type(value).__name__}")
        if not self.task_id.strip():
            raise ValueError("task_id must not be empty")
        if self.repo_visibility not in REPO_VISIBILITIES:
            raise ValueError(
                f"repo_visibility must be one of {REPO_VISIBILITIES}, got {self.repo_visibility!r}"
            )
        if self.status not in ATTEMPT_STATUSES:
            raise ValueError(f"status must be one of {ATTEMPT_STATUSES}, got {self.status!r}")
        if isinstance(self.attempt_number, bool) or not isinstance(self.attempt_number, int):
            raise TypeError(
                f"attempt_number must be an int, got {type(self.attempt_number).__name__}"
            )
        if self.attempt_number < 1:
            raise ValueError("attempt_number must be at least 1")
        for name in ("execution_cost", "verification_cost"):
            object.__setattr__(self, name, _to_decimal(name, getattr(self, name)))

    @property
    def total_cost(self) -> Decimal:
        """Execution plus verification cost of this attempt."""
        return self.execution_cost + self.verification_cost


@dataclass(frozen=True)
class CostBreakdown:
    """Cost per accepted outcome for one group of attempts."""

    tasks: int
    attempts: int
    retries: int
    accepted_outcomes: int
    rejected_attempts: int
    failed_attempts: int
    acceptance_rate: Decimal | None
    execution_cost: Decimal
    verification_cost: Decimal
    total_cost: Decimal
    wasted_cost: Decimal
    accepted_attempt_cost: Decimal
    cost_per_accepted_outcome: Decimal | None
    overhead_multiplier: Decimal | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result: dict[str, object] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            result[item.name] = str(value) if isinstance(value, Decimal) else value
        return result


@dataclass(frozen=True)
class CostPerAcceptReport:
    """Overall breakdown plus one breakdown per repo visibility."""

    overall: CostBreakdown
    by_visibility: dict[str, CostBreakdown]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {
            "overall": self.overall.to_dict(),
            "by_visibility": {
                name: breakdown.to_dict() for name, breakdown in self.by_visibility.items()
            },
        }


def _validate(attempts: list[AttemptRecord]) -> None:
    by_task: dict[str, list[AttemptRecord]] = {}
    for attempt in attempts:
        if not isinstance(attempt, AttemptRecord):
            raise TypeError(f"attempts must be AttemptRecord, got {type(attempt).__name__}")
        by_task.setdefault(attempt.task_id, []).append(attempt)
    for task_id, task_attempts in by_task.items():
        if len({attempt.repo_visibility for attempt in task_attempts}) > 1:
            raise ValueError(f"task {task_id!r} mixes public repo and private repo attempts")
        numbers = [attempt.attempt_number for attempt in task_attempts]
        if len(set(numbers)) != len(numbers):
            raise ValueError(f"task {task_id!r} has duplicate attempt numbers")
        accepted = [a.attempt_number for a in task_attempts if a.status == "accepted"]
        if len(accepted) > 1:
            raise ValueError(f"task {task_id!r} has more than one accepted attempt")
        if accepted and max(numbers) > accepted[0]:
            raise ValueError(f"task {task_id!r} has attempts after its accepted attempt")


def _breakdown(attempts: list[AttemptRecord]) -> CostBreakdown:
    tasks = len({attempt.task_id for attempt in attempts})
    accepted = sum(1 for attempt in attempts if attempt.status == "accepted")
    execution = sum((a.execution_cost for a in attempts), Decimal("0"))
    verification = sum((a.verification_cost for a in attempts), Decimal("0"))
    total = execution + verification
    accepted_cost = sum(
        (a.total_cost for a in attempts if a.status == "accepted"), Decimal("0")
    )
    return CostBreakdown(
        tasks=tasks,
        attempts=len(attempts),
        retries=len(attempts) - tasks,
        accepted_outcomes=accepted,
        rejected_attempts=sum(1 for a in attempts if a.status == "rejected"),
        failed_attempts=sum(1 for a in attempts if a.status == "failed"),
        acceptance_rate=_ratio(Decimal(accepted), Decimal(tasks)),
        execution_cost=_money(execution),
        verification_cost=_money(verification),
        total_cost=_money(total),
        wasted_cost=_money(total - accepted_cost),
        accepted_attempt_cost=_money(accepted_cost),
        cost_per_accepted_outcome=None if accepted == 0 else _money(total / accepted),
        overhead_multiplier=_ratio(total, accepted_cost),
    )


def calculate_cost_per_accept(attempts: Iterable[AttemptRecord]) -> CostPerAcceptReport:
    """Return the :class:`CostPerAcceptReport` for ``attempts``.

    Raises ``TypeError`` for non-:class:`AttemptRecord` items and
    ``ValueError`` when a task mixes visibilities, repeats an attempt number,
    has several accepted attempts or has attempts after its accepted one.
    """
    records = list(attempts)
    _validate(records)
    return CostPerAcceptReport(
        overall=_breakdown(records),
        by_visibility={
            visibility: _breakdown([a for a in records if a.repo_visibility == visibility])
            for visibility in REPO_VISIBILITIES
        },
    )


def _percent(value: Decimal | None) -> str:
    if value is None:
        return "n/a"
    return f"{(value * 100).quantize(_CENTS, rounding=ROUND_HALF_UP)}%"


def _amount(value: Decimal | None) -> str:
    return "n/a" if value is None else f"{value:,}"


def _multiplier(value: Decimal | None) -> str:
    return "n/a" if value is None else f"{value}x"


def render_cost_per_accept_markdown(report: CostPerAcceptReport) -> str:
    """Render ``report`` as a Graded Markdown table ending with a newline."""
    columns = [("Overall", report.overall)]
    columns.extend(
        (visibility.capitalize(), report.by_visibility[visibility])
        for visibility in REPO_VISIBILITIES
    )
    rows = [
        ("Tasks", lambda b: str(b.tasks)),
        ("Attempts", lambda b: str(b.attempts)),
        ("Retries", lambda b: str(b.retries)),
        ("Accepted outcomes", lambda b: str(b.accepted_outcomes)),
        ("Rejected attempts", lambda b: str(b.rejected_attempts)),
        ("Failed attempts", lambda b: str(b.failed_attempts)),
        ("Acceptance rate", lambda b: _percent(b.acceptance_rate)),
        ("Execution cost", lambda b: _amount(b.execution_cost)),
        ("Verification cost", lambda b: _amount(b.verification_cost)),
        ("Total cost", lambda b: _amount(b.total_cost)),
        ("Wasted cost", lambda b: _amount(b.wasted_cost)),
        ("Cost per accepted outcome", lambda b: _amount(b.cost_per_accepted_outcome)),
        ("Overhead multiplier", lambda b: _multiplier(b.overhead_multiplier)),
    ]
    header = "| Metric | " + " | ".join(label for label, _ in columns) + " |"
    divider = "| --- |" + " --- |" * len(columns)
    lines = ["# Graded harness eval cost per accepted outcome", "", header, divider]
    for label, render in rows:
        cells = " | ".join(render(breakdown) for _, breakdown in columns)
        lines.append(f"| {label} | {cells} |")
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"
