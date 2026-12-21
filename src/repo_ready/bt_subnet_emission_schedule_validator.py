"""Validate subnet emission split schedules.

A subnet emission schedule is a sequence of entries, each taking effect at a
``start_block`` and splitting emission between five components: ``owner``,
``validator``, ``miner``, ``gamma`` and ``recycle``.  Every split must name
exactly those components, each share must be a finite percentage between 0
and 100, and the shares must sum to exactly 100 percent.  Entries must start
at non-negative block heights in strictly increasing order.

Shares are compared with :class:`decimal.Decimal` arithmetic so the check is
exact and deterministic: ``int`` and ``Decimal`` values are used as given and
``float`` values are read via their shortest ``repr`` (``33.3`` is treated as
``Decimal("33.3")``), so ``33.3 + 33.3 + 33.4`` sums to exactly 100.

:func:`validate_schedule` collects every problem as an :class:`Issue` in an
:class:`EmissionScheduleReport`; :func:`assert_valid_schedule` raises
:class:`EmissionScheduleError` instead, and :func:`render_report` formats a
report as plain text suitable for a public repo or private repo review.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

COMPONENTS: tuple[str, ...] = ("owner", "validator", "miner", "gamma", "recycle")
TOTAL_PERCENT = Decimal(100)
SIGNATURE = "-- The Ormas team"


class EmissionScheduleError(ValueError):
    """Raised by :func:`assert_valid_schedule` for an invalid schedule."""

    def __init__(self, report: EmissionScheduleReport) -> None:
        self.report = report
        super().__init__(render_report(report, signed=False))


@dataclass(frozen=True)
class Issue:
    """One problem found in a schedule.

    ``entry_index`` is the position of the offending entry, or ``None`` for
    problems with the schedule as a whole.  ``component`` names the split
    component involved, if any.
    """

    entry_index: int | None
    code: str
    message: str
    component: str | None = None

    def describe(self) -> str:
        where = "schedule" if self.entry_index is None else f"entry {self.entry_index}"
        return f"{where}: [{self.code}] {self.message}"


@dataclass(frozen=True)
class EmissionScheduleReport:
    """Result of validating a schedule; ``ok`` is true when there are no issues."""

    entry_count: int
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def to_percent(value: object) -> Decimal:
    """Convert a share to an exact finite :class:`Decimal`.

    Accepts ``int``, ``float`` and ``Decimal``; ``bool``, other types and
    non-finite values raise :class:`TypeError` or :class:`ValueError`.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"share must be a number, got {type(value).__name__}")
    try:
        percent = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except InvalidOperation:
        raise ValueError(f"share is not a valid number: {value!r}") from None
    if not percent.is_finite():
        raise ValueError(f"share must be finite, got {value!r}")
    return percent


def validate_split(split: object, entry_index: int | None = None) -> tuple[Issue, ...]:
    """Return the issues in one emission split mapping (empty if valid)."""
    if not isinstance(split, Mapping):
        return (
            Issue(entry_index, "invalid_split", "split must be a mapping of component to percent"),
        )

    issues: list[Issue] = []
    unknown = sorted(str(key) for key in split if key not in COMPONENTS)
    for key in unknown:
        issues.append(Issue(entry_index, "unknown_component", f"unknown component {key!r}", key))

    total = Decimal(0)
    sum_is_known = not unknown
    for component in COMPONENTS:
        if component not in split:
            message = f"missing component {component!r}"
            issues.append(Issue(entry_index, "missing_component", message, component))
            sum_is_known = False
            continue
        try:
            percent = to_percent(split[component])
        except (TypeError, ValueError) as error:
            issues.append(Issue(entry_index, "invalid_value", f"{component}: {error}", component))
            sum_is_known = False
            continue
        if percent < 0:
            message = f"{component} is negative: {percent}%"
            issues.append(Issue(entry_index, "negative_value", message, component))
        elif percent > TOTAL_PERCENT:
            message = f"{component} exceeds 100%: {percent}%"
            issues.append(Issue(entry_index, "exceeds_total", message, component))
        total += percent

    if sum_is_known and total != TOTAL_PERCENT:
        issues.append(
            Issue(entry_index, "sum_mismatch", f"shares sum to {total}%, expected exactly 100%")
        )
    return tuple(issues)


def validate_schedule(schedule: Iterable[object]) -> EmissionScheduleReport:
    """Validate a schedule of ``{"start_block": int, "split": {...}}`` entries."""
    if isinstance(schedule, (str, bytes, Mapping)):
        issue = Issue(None, "invalid_schedule", "schedule must be a sequence of entries")
        return EmissionScheduleReport(0, (issue,))
    try:
        entries = list(schedule)
    except TypeError:
        issue = Issue(None, "invalid_schedule", "schedule must be a sequence of entries")
        return EmissionScheduleReport(0, (issue,))
    if not entries:
        issue = Issue(None, "empty_schedule", "schedule has no entries")
        return EmissionScheduleReport(0, (issue,))

    issues: list[Issue] = []
    previous_block: int | None = None
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            issues.append(Issue(index, "invalid_entry", "entry must be a mapping"))
            continue
        extra = sorted(str(key) for key in entry if key not in ("start_block", "split"))
        for key in extra:
            issues.append(Issue(index, "unknown_field", f"unknown entry field {key!r}"))

        start_block = entry.get("start_block")
        if isinstance(start_block, bool) or not isinstance(start_block, int) or start_block < 0:
            issues.append(
                Issue(
                    index,
                    "invalid_start_block",
                    f"start_block must be a non-negative integer, got {start_block!r}",
                )
            )
        else:
            if previous_block is not None and start_block <= previous_block:
                issues.append(
                    Issue(
                        index,
                        "non_increasing_start_block",
                        f"start_block {start_block} does not follow {previous_block}",
                    )
                )
            previous_block = start_block

        if "split" not in entry:
            issues.append(Issue(index, "invalid_split", "entry has no split"))
        else:
            issues.extend(validate_split(entry["split"], index))
    return EmissionScheduleReport(len(entries), tuple(issues))


def assert_valid_schedule(schedule: Iterable[object]) -> EmissionScheduleReport:
    """Validate ``schedule`` and raise :class:`EmissionScheduleError` if invalid."""
    report = validate_schedule(schedule)
    if not report.ok:
        raise EmissionScheduleError(report)
    return report


def render_report(report: EmissionScheduleReport, *, signed: bool = True) -> str:
    """Format ``report`` as plain text, optionally signed by the Ormas team."""
    if report.ok:
        noun = "entry" if report.entry_count == 1 else "entries"
        lines = [f"Emission schedule OK: {report.entry_count} {noun} validated."]
    else:
        lines = [f"Emission schedule invalid: {len(report.issues)} issue(s)."]
        lines.extend(f"  {issue.describe()}" for issue in report.issues)
    if signed:
        lines.append(SIGNATURE)
    return "\n".join(lines)
