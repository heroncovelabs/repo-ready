"""Deterministic selector for verification test commands under a wall-time budget.

When a change lands in a public repo or a private repo, re-running every test
is often too slow for a Graded verification step. ``allocate_test_budget``
picks the subset of affected, high-signal tests that fits a target wall-time
budget:

- tests not affected by the change are skipped (``not_affected``);
- tests whose signal is below ``min_signal`` are skipped (``low_signal``);
- the remaining tests are packed with an exact 0/1 knapsack that maximises,
  in order, total signal, number of tests and then the least runtime used;
- anything that does not fit is skipped (``over_budget``).

Runtimes are rounded *up* and the budget *down* to ``resolution_s`` steps, so
the selected tests never exceed the budget. Candidates are processed in
``test_id`` order, so equal inputs always produce the same selection.

``build_test_command`` turns a selection into a shell-safe command line, and
``render_allocation_summary`` produces a short Markdown summary signed by
"The Ormas team".
"""

from __future__ import annotations

import math
import shlex
from dataclasses import dataclass

NOT_AFFECTED = "not_affected"
LOW_SIGNAL = "low_signal"
OVER_BUDGET = "over_budget"

DEFAULT_MIN_SIGNAL = 0.5
DEFAULT_RESOLUTION_S = 1.0
MAX_BUDGET_UNITS = 1_000_000
SIGNAL_SCALE = 10_000
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class CandidateTest:
    """One test that could be run, with its expected cost and value.

    ``signal`` is in ``[0, 1]``: how likely the test is to catch a regression
    in the change under verification.
    """

    test_id: str
    runtime_s: float
    signal: float
    affected: bool = True


@dataclass(frozen=True)
class SkippedTest:
    test_id: str
    reason: str


@dataclass(frozen=True)
class AllocationResult:
    budget_s: float
    selected: tuple[CandidateTest, ...]
    skipped: tuple[SkippedTest, ...]

    @property
    def selected_ids(self) -> tuple[str, ...]:
        return tuple(test.test_id for test in self.selected)

    @property
    def total_runtime_s(self) -> float:
        return math.fsum(test.runtime_s for test in self.selected)

    @property
    def total_signal(self) -> float:
        return math.fsum(test.signal for test in self.selected)


def _validate_candidates(candidates: list[CandidateTest]) -> None:
    seen: set[str] = set()
    for test in candidates:
        if not isinstance(test, CandidateTest):
            raise TypeError(f"expected CandidateTest, got {type(test).__name__}")
        if not isinstance(test.test_id, str) or not test.test_id.strip():
            raise ValueError("test_id must be a non-empty string")
        if test.test_id in seen:
            raise ValueError(f"duplicate test_id: {test.test_id!r}")
        seen.add(test.test_id)
        if not _is_real(test.runtime_s) or test.runtime_s < 0:
            raise ValueError(f"runtime_s must be a finite number >= 0 for {test.test_id!r}")
        if not _is_real(test.signal) or not 0.0 <= test.signal <= 1.0:
            raise ValueError(f"signal must be within [0, 1] for {test.test_id!r}")
        if not isinstance(test.affected, bool):
            raise TypeError(f"affected must be a bool for {test.test_id!r}")


def _is_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def allocate_test_budget(
    candidates: list[CandidateTest] | tuple[CandidateTest, ...],
    budget_s: float,
    *,
    min_signal: float = DEFAULT_MIN_SIGNAL,
    resolution_s: float = DEFAULT_RESOLUTION_S,
) -> AllocationResult:
    """Select the best affected, high-signal tests that fit within ``budget_s``.

    Raises ``ValueError`` for invalid budgets, thresholds or candidates and
    ``TypeError`` for values of the wrong type.
    """
    if not _is_real(budget_s) or budget_s <= 0:
        raise ValueError("budget_s must be a finite number > 0")
    if not _is_real(min_signal) or not 0.0 <= min_signal <= 1.0:
        raise ValueError("min_signal must be within [0, 1]")
    if not _is_real(resolution_s) or resolution_s <= 0:
        raise ValueError("resolution_s must be a finite number > 0")
    capacity = math.floor(budget_s / resolution_s + 1e-9)
    if capacity > MAX_BUDGET_UNITS:
        raise ValueError(
            f"budget_s / resolution_s must not exceed {MAX_BUDGET_UNITS} steps"
        )

    _validate_candidates(list(candidates))
    ordered = sorted(candidates, key=lambda test: test.test_id)

    skipped: list[SkippedTest] = []
    eligible: list[tuple[CandidateTest, int]] = []
    for test in ordered:
        if not test.affected:
            skipped.append(SkippedTest(test.test_id, NOT_AFFECTED))
        elif test.signal < min_signal:
            skipped.append(SkippedTest(test.test_id, LOW_SIGNAL))
        else:
            units = max(0, math.ceil(test.runtime_s / resolution_s - 1e-9))
            if units > capacity:
                skipped.append(SkippedTest(test.test_id, OVER_BUDGET))
            else:
                eligible.append((test, units))

    chosen = _knapsack(eligible, capacity)
    selected = tuple(test for index, (test, _) in enumerate(eligible) if index in chosen)
    skipped.extend(
        SkippedTest(test.test_id, OVER_BUDGET)
        for index, (test, _) in enumerate(eligible)
        if index not in chosen
    )
    skipped.sort(key=lambda entry: entry.test_id)
    return AllocationResult(budget_s=float(budget_s), selected=selected, skipped=tuple(skipped))


def _knapsack(items: list[tuple[CandidateTest, int]], capacity: int) -> set[int]:
    """Return indices maximising (signal, count, -units) within ``capacity``."""
    # Integer signal points keep the comparison exact and order-independent.
    best: list[tuple[int, int, int]] = [(0, 0, 0)] * (capacity + 1)
    taken: list[list[bool]] = []
    for test, units in items:
        points = round(test.signal * SIGNAL_SCALE)
        row = [False] * (capacity + 1)
        for room in range(capacity, units - 1, -1):
            signal, count, neg_units = best[room - units]
            option = (signal + points, count + 1, neg_units - units)
            if option > best[room]:
                best[room] = option
                row[room] = True
        taken.append(row)

    chosen: set[int] = set()
    room = capacity
    for index in range(len(items) - 1, -1, -1):
        if taken[index][room]:
            chosen.add(index)
            room -= items[index][1]
    return chosen


def build_test_command(base_command: str, result: AllocationResult) -> str:
    """Append the selected test ids to ``base_command`` as shell-quoted arguments."""
    if not base_command.strip():
        raise ValueError("base_command must be a non-empty string")
    if not result.selected:
        return ""
    return " ".join([base_command.strip(), shlex.join(result.selected_ids)])


def render_allocation_summary(result: AllocationResult, base_command: str) -> str:
    """Render a short Markdown summary of the allocation for a PR comment."""
    command = build_test_command(base_command, result)
    lines = [
        "## Graded verification test budget",
        "",
        f"- Budget: {result.budget_s:.1f}s",
        f"- Selected: {len(result.selected)} test(s), "
        f"{result.total_runtime_s:.1f}s estimated",
        f"- Skipped: {len(result.skipped)} test(s)",
        "",
    ]
    if command:
        lines += ["```sh", command, "```", ""]
    else:
        lines += ["No affected high-signal tests fit within the budget.", ""]
    for entry in result.skipped:
        lines.append(f"- `{entry.test_id}`: {entry.reason}")
    if result.skipped:
        lines.append("")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines) + "\n"


def test_allocate_test_budget_prefers_signal_within_budget() -> None:
    result = allocate_test_budget(
        [
            CandidateTest("tests/a.py", 5.0, 0.9),
            CandidateTest("tests/b.py", 4.0, 0.6),
            CandidateTest("tests/c.py", 3.0, 0.7),
        ],
        8.0,
    )
    assert result.selected_ids == ("tests/a.py", "tests/c.py")
    assert [entry.reason for entry in result.skipped] == [OVER_BUDGET]


def test_build_test_command_quotes_ids() -> None:
    result = allocate_test_budget([CandidateTest("tests/x y.py", 1.0, 1.0)], 2.0)
    assert build_test_command("pytest -q", result) == "pytest -q 'tests/x y.py'"
